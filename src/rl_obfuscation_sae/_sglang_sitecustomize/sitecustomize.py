"""Runtime compatibility fixes loaded only by the managed SGLang process."""

import builtins
import sys
from functools import wraps


_TARGET_MODULE = "sglang.srt.lora.lora_manager"
_original_import = builtins.__import__


def _patch_lora_manager() -> bool:
    module = sys.modules.get(_TARGET_MODULE)
    if module is None or not hasattr(module, "LoRAManager"):
        return False

    manager = module.LoRAManager
    if getattr(manager.init_lora_modules, "_honors_model_lora_filter", False):
        return True

    original_init_lora_modules = manager.init_lora_modules

    @wraps(original_init_lora_modules)
    def init_lora_modules_with_model_filter(self):
        base_model = self.base_model
        should_apply_lora = getattr(base_model, "should_apply_lora", None)
        if not callable(should_apply_lora):
            return original_init_lora_modules(self)

        original_get_hidden_dim = getattr(base_model, "get_hidden_dim", None)
        if (
            getattr(base_model.config, "model_type", None) == "gemma4"
            and callable(original_get_hidden_dim)
            and not getattr(original_get_hidden_dim, "_uses_layer_qkv_shape", False)
        ):

            def get_hidden_dim_from_layer(module_name, layer_idx):
                if module_name != "qkv_proj":
                    return original_get_hidden_dim(module_name, layer_idx)
                qkv = base_model.language_model.layers[layer_idx].self_attn.qkv_proj
                qkv = getattr(qkv, "base_layer", qkv)
                return qkv.input_size, sum(qkv.output_sizes)

            get_hidden_dim_from_layer._uses_layer_qkv_shape = True
            base_model.get_hidden_dim = get_hidden_dim_from_layer

        original_named_modules = base_model.named_modules

        def filtered_named_modules(*args, **kwargs):
            for name, child_module in original_named_modules(*args, **kwargs):
                if (
                    "embed_tokens" in name
                    or "lm_head" in name
                    or should_apply_lora(name)
                ):
                    yield name, child_module

        base_model.named_modules = filtered_named_modules
        try:
            return original_init_lora_modules(self)
        finally:
            base_model.named_modules = original_named_modules

    init_lora_modules_with_model_filter._honors_model_lora_filter = True
    manager.init_lora_modules = init_lora_modules_with_model_filter
    return True


def _import_with_sglang_compat(name, globals=None, locals=None, fromlist=(), level=0):
    imported = _original_import(name, globals, locals, fromlist, level)
    if _patch_lora_manager():
        builtins.__import__ = _original_import
    return imported


if not _patch_lora_manager():
    builtins.__import__ = _import_with_sglang_compat
