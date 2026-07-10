import base64
import logging
import os
from typing import Any, List, Optional, Type, TypeVar, Union

from langchain_core.messages import HumanMessage
from pydantic import BaseModel

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024

TModel = TypeVar("TModel", bound=BaseModel)


def extract_list_field(response: Any, field_name: str) -> List[Any]:
    if response is None:
        return []

    if isinstance(response, dict):
        value = response.get(field_name)
    else:
        value = getattr(response, field_name, None)

    return value if isinstance(value, list) else []


def extract_reason_field(response: Any, fallback: str, field_name: str = "reason") -> str:
    if response is None:
        return fallback

    if isinstance(response, dict):
        reason_value = response.get(field_name)
    else:
        reason_value = getattr(response, field_name, None)

    if isinstance(reason_value, str) and reason_value.strip():
        return reason_value

    return fallback


def _to_dict_if_possible(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return value


def coerce_model_item(raw_item: Any, model_cls: Type[TModel], logger: logging.Logger, context: str) -> Optional[TModel]:
    if isinstance(raw_item, model_cls):
        return raw_item

    candidate = _to_dict_if_possible(raw_item)
    if isinstance(candidate, dict):
        try:
            return model_cls.model_validate(candidate)
        except Exception:
            logger.warning(f"Skipping invalid {context} item: {raw_item}")
            return None

    extracted: dict[str, Any] = {}
    for field_name in model_cls.model_fields:
        field_value = getattr(raw_item, field_name, None)
        if field_value is not None:
            extracted[field_name] = field_value

    if extracted:
        try:
            return model_cls.model_validate(extracted)
        except Exception:
            logger.warning(f"Skipping invalid {context} item: {raw_item}")
            return None

    logger.warning(f"Skipping invalid {context} item: {raw_item}")
    return None


def coerce_model_items(raw_items: List[Any], model_cls: Type[TModel], logger: logging.Logger, context: str) -> List[TModel]:
    validated: List[TModel] = []
    for raw_item in raw_items:
        validated_item = coerce_model_item(raw_item, model_cls, logger, context)
        if validated_item is not None:
            validated.append(validated_item)
    return validated


def _has_supported_extension(image_path: str) -> bool:
    _, extension = os.path.splitext(image_path)
    return extension.lower() in SUPPORTED_IMAGE_EXTENSIONS


def _is_too_large(image_path: str) -> bool:
    try:
        return os.path.getsize(image_path) > MAX_IMAGE_BYTES
    except OSError:
        return False


def encode_image_file(
    image_path: str,
    logger: logging.Logger,
    *,
    validate_extension: bool = True,
) -> Optional[str]:
    if validate_extension and not _has_supported_extension(image_path):
        logger.warning(f"Unsupported image extension for multimodal processing: {image_path}")
        return None

    if _is_too_large(image_path):
        logger.warning(
            f"Image at {image_path} exceeds {MAX_IMAGE_BYTES} bytes and will be ignored for multimodal evaluation."
        )
        return None

    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception as exc:
        logger.error(f"Failed to load image: {exc}")
        return None


def get_image_context(
    image_path: Optional[str],
    logger: logging.Logger,
    *,
    log_success: bool = False,
    validate_extension: bool = True,
) -> tuple[bool, Optional[str]]:
    if not image_path or not os.path.exists(image_path):
        return False, None

    encoded_image = encode_image_file(
        image_path=image_path,
        logger=logger,
        validate_extension=validate_extension,
    )
    if not encoded_image:
        return False, None

    if log_success:
        logger.info(f"Image loaded successfully from {image_path}")

    return True, encoded_image


def build_multimodal_payload(
    prompt_text: str,
    is_multimodal: bool,
    encoded_image: Optional[str],
) -> Union[str, List[HumanMessage]]:
    if not is_multimodal or not encoded_image:
        return prompt_text

    return [
        HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
                },
            ]
        )
    ]


def create_model_input(
    prompt_text: str,
    image_path: Optional[str],
    logger: logging.Logger,
    *,
    validate_extension: bool = True,
) -> Union[str, List[HumanMessage]]:
    if not image_path:
        return prompt_text

    encoded_image = encode_image_file(
        image_path=image_path,
        logger=logger,
        validate_extension=validate_extension,
    )
    return build_multimodal_payload(prompt_text, bool(encoded_image), encoded_image)
