def get_model(config):
    model_name = config.model_name
    if "Llama-3.1" in model_name:
        from mosaic.model.llama3 import llama
        return llama(config)
    elif "Qwen2.5" in model_name:
        from mosaic.model.qwen2 import qwen2_5
        return qwen2_5(config)
    elif "GLM" in model_name:
        from mosaic.model.glm4_5 import glm4_5
        return glm4_5(config)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
