import torch
import random
import folder_paths
import os

script_directory = os.path.dirname(os.path.abspath(__file__))

if not 'mmaudio' in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path('mmaudio', os.path.join(folder_paths.models_dir, 'mmaudio'))

from .mmaudio.eval_utils import ModelConfig, generate, load_video, make_video                  
from .mmaudio.model.flow_matching import FlowMatching
from .mmaudio.model.networks import MMAudio, get_my_mmaudio
from .mmaudio.model.utils.features_utils import FeaturesUtils

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
        
class AlterMMAudioConfig:
    def INPUT_TYPES(s):
        return {
            'required': {},
        }
        
    RETURN_TYPES = ('MMAUDIO_CONFIG',)
    RETURN_NAMES = ('config', )
    FUNCTION = 'execute'
    CATEGORY = 'MMAudio'    
    
    def execute(self):
        model: ModelConfig = ModelConfig(
            model_name='large_44k_v2',
            model_path=folder_paths.get_full_path_or_raise('mmaudio', 'mmaudio_large_44k_v2.pth'),
            vae_path=folder_paths.get_full_path_or_raise('mmaudio', 'v1-44.pth'),
            bigvgan_16k_path=None,
            mode = '44k',
            synchformer_ckpt=folder_paths.get_full_path_or_raise('mmaudio', 'synchformer_state_dict.pth'),
        )
        return (model, )

class AlterMMAudioModelLoader:
    def INPUT_TYPES(s):
        return {
            'required': {
                'config': ('MMAUDIO_CONFIG', ),
                'precision': (['half', 'full'], {'default': 'half'}, {'tooltip': 'Half = bf16; Full = fp32'}),
                'device': (['cuda', 'cpu'], {'default': 'cuda'}),
            },
        }

    RETURN_TYPES = ('MMAUDIO_MODEL',)
    RETURN_NAMES = ('model', )
    FUNCTION = 'execute'
    CATEGORY = 'MMAudio'

    def execute(self, config, precision, device):
        dtype = torch.float32 if precision == 'full' else torch.bfloat16
        net: MMAudio = get_my_mmaudio(config.model_name).to(device, dtype).eval()
        net.load_weights(torch.load(config.model_path, map_location=device, weights_only=True))
        return (net, )
    
class AlterMMAudioFeatureUtils:
    def INPUT_TYPES(s):
        return {
            'required': {
                'config': ('MMAUDIO_CONFIG', ),
            },
        }

    RETURN_TYPES = ('MMAUDIO_FEATURE_UTILS',)
    RETURN_NAMES = ('feature_utils', )
    FUNCTION = 'execute'
    CATEGORY = 'MMAudio'

    def execute(self, config):
        feature_utils = FeaturesUtils(
            tod_vae_ckpt=config.vae_path,
            synchformer_ckpt=config.synchformer_ckpt,
            enable_conditions=True,
            mode=config.mode,
            bigvgan_vocoder_ckpt=config.bigvgan_16k_path,
            need_vae_encoder=False
        )
        feature_utils = feature_utils.to('cuda', torch.float32).eval()
        return (feature_utils, )

class AlterMMAudioSampler:
    def INPUT_TYPES(s):
        return {
            'required': {
                'model': ('MMAUDIO_MODEL', ),
                'feature_utils': ('FEATUREUTILS', ),
                'video_path': ('STRING', {'default': 'demo.mp4'}, ),
                'duration': ('FLOAT', {'default': 8.0}),
                'positive': ('STRING', {'default': '', 'multiline': True}),
                'negative': ('STRING', {'default': '', 'multiline': True}),
                'cfg': ('FLOAT', ),
                'num_steps': ('INT', ),
                'output_dir': ('STRING', {'default': './output'})
            },
        }

    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('filename', )
    FUNCTION = 'execute'
    CATEGORY = 'MMAudio'

    def execute(self, model, feature_utils, video_path, duration, positive, negative, cfg, num_steps, output_dir):
        video_info = load_video(video_path, duration)
        clip_frames = video_info.clip_frames
        sync_frames = video_info.sync_frames
        duration = video_info.duration_sec
        # if mask_away_clip:
        #     clip_frames = None
        # else:
        clip_frames = clip_frames.unsqueeze(0)
        sync_frames = sync_frames.unsqueeze(0)
        
        seq_cfg = model.seq_cfg
        seq_cfg.duration = duration
        model.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)
        
        rng = torch.Generator(device='cuda')
        rng.manual_seed(random.randint(1, 2*64))
        fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=num_steps)
        
        audios = generate(
            clip_frames,
            sync_frames, [positive],
            negative_text=[negative],
            feature_utils=feature_utils,
            net=model,
            fm=fm,
            rng=rng,
            cfg_strength=cfg
        )
        audio = audios.float().cpu()[0]
        video_save_path = output_dir / f'{video_path.stem}.mp4'
        make_video(video_info, video_save_path, audio, sampling_rate=seq_cfg.sampling_rate)
        return (video_save_path, )

NODE_CLASS_MAPPINGS = {
    'AlterMMAudioConfig': AlterMMAudioConfig,
    'AlterMMAudioModelLoader': AlterMMAudioModelLoader,
    'AlterMMAudioFeatureUtils': AlterMMAudioFeatureUtils,
    'AlterMMAudioSampler': AlterMMAudioSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    'AlterMMAudioConfig': 'Alter MMAudio Config',
    'AlterMMAudioModelLoader': 'Alter MMAudio Model Loader',
    'AlterMMAudioFeatureUtils': 'Alter MMAudio Feature Utils',
    'AlterMMAudioSampler': 'Alter MMAudio Sampler',
}