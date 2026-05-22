MODEL_REGISTRY = {
    "sentiment_whitepeak": {
        "type": "hf_pipeline",
        "task": "text-classification",
        "model_id": "WhitePeak/bert-base-cased-Korean-sentiment",
        "enabled_by_default": True,
        "purpose": "Korean positive/negative sentiment baseline",
    },
    "sentiment_qwen3": {
        "type": "hf_pipeline",
        "task": "text-classification",
        "model_id": "LLM-SocialMedia/Qwen3-8B-Korean-Sentiment",
        "enabled_by_default": False,
        "purpose": "LLM-based Korean sentiment comparison",
    },
    "emotion_roberta": {
        "type": "hf_pipeline",
        "task": "text-classification",
        "model_id": "Seonghaa/korean-emotion-classifier-roberta",
        "enabled_by_default": True,
        "purpose": "Six-class Korean emotion classification",
    },
    "emotion_kote": {
        "type": "hf_pipeline",
        "task": "text-classification",
        "model_id": "searle-j/kote_for_easygoing_people",
        "enabled_by_default": False,
        "purpose": "Korean multi-label emotion tagging",
    },
    "spam_sms": {
        "type": "hf_pipeline",
        "task": "text-classification",
        "model_id": "blockenters/sms-spam-classifier",
        "enabled_by_default": True,
        "purpose": "Korean SMS spam baseline",
    },
    "spam_youtube": {
        "type": "hf_pipeline",
        "task": "text-classification",
        "model_id": "MisileLab/noMoreSpamYT",
        "enabled_by_default": True,
        "purpose": "Korean YouTube spam or promotional comment detection",
    },
    "zero_shot_ad": {
        "type": "hf_zero_shot",
        "task": "zero-shot-classification",
        "model_id": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "enabled_by_default": True,
        "labels": [
            "advertisement",
            "normal user review",
            "spam",
            "AI-generated promotional text",
        ],
        "purpose": "Zero-shot ad-like text detection",
    },
    "xdac": {
        "type": "xdac_custom",
        "repo_id": "keepsteady/XDAC_obs",
        "enabled_by_default": True,
        "purpose": "Korean LLM-generated news comment detection and attribution",
    },
}

