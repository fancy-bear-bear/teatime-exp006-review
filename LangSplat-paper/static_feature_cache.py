"""Cache immutable per-view target tensors without changing their values."""
from pathlib import Path
from scene.cameras import Camera


def install_target_cache():
    original=Camera.get_language_feature
    entries={}
    def cached(camera,language_feature_dir,feature_level):
        key=(str(Path(language_feature_dir).resolve()),camera.image_name,int(feature_level),
             camera.image_height,camera.image_width)
        if key not in entries:
            value=original(camera,language_feature_dir,feature_level)
            if any(tensor.requires_grad for tensor in value):
                raise ValueError('Training targets must not require gradients')
            entries[key]=value
        return entries[key]
    Camera.get_language_feature=cached
    return original,entries
