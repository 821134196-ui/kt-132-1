import os
from typing import List, Optional, Tuple, Dict, Any
import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from PIL import Image

from image_preprocessor.models import PreprocessResult, FieldImage
from template_manager.models import TemplateDefinition, BoundingBox, FieldDefinition
from config import PreprocessConfig


class ImagePreprocessor:
    def __init__(self, config: PreprocessConfig = None):
        self.config = config or PreprocessConfig()

    def load_image(self, image_path: str) -> np.ndarray:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        if CV2_AVAILABLE:
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Failed to load image: {image_path}")
            return img
        else:
            img = Image.open(image_path)
            return np.array(img)

    def to_gray(self, image: np.ndarray) -> np.ndarray:
        if CV2_AVAILABLE and len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if len(image.shape) == 3:
            return np.dot(image[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        return image

    def denoise(self, image: np.ndarray) -> np.ndarray:
        if not CV2_AVAILABLE:
            return image
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(
                image, None, self.config.denoise_strength,
                self.config.denoise_strength, 7, 21
            )
        else:
            return cv2.fastNlMeansDenoising(
                image, None, self.config.denoise_strength, 7, 21
            )

    def binarize(self, image: np.ndarray) -> np.ndarray:
        gray = self.to_gray(image)
        if not CV2_AVAILABLE:
            threshold = 127
            return (gray > threshold).astype(np.uint8) * 255
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, self.config.threshold_block_size, self.config.threshold_C
        )

    def detect_skew_angle(self, image: np.ndarray) -> float:
        if not CV2_AVAILABLE:
            return 0.0
        gray = self.to_gray(image)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 10:
            return 0.0
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        return angle if abs(angle) <= self.config.deskew_max_angle else 0.0

    def deskew(self, image: np.ndarray, angle: Optional[float] = None) -> np.ndarray:
        if not CV2_AVAILABLE:
            return image
        if angle is None:
            angle = self.detect_skew_angle(image)
        if abs(angle) < 0.5:
            return image
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def perspective_transform(
        self,
        image: np.ndarray,
        src_points: List[Tuple[int, int]],
        dst_size: Tuple[int, int]
    ) -> Optional[np.ndarray]:
        if not CV2_AVAILABLE or len(src_points) != 4:
            return None
        try:
            src_pts = np.float32(src_points)
            dst_pts = np.float32([
                [0, 0],
                [dst_size[0], 0],
                [dst_size[0], dst_size[1]],
                [0, dst_size[1]],
            ])
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            return cv2.warpPerspective(image, M, dst_size)
        except Exception:
            return None

    def align_to_template(
        self,
        image: np.ndarray,
        template: TemplateDefinition
    ) -> np.ndarray:
        if len(template.anchor_points) >= 4 and CV2_AVAILABLE:
            try:
                src_points = [
                    (int(ap["src_x"]), int(ap["src_y"]))
                    for ap in template.anchor_points[:4]
                ]
                ref_w = template.anchor_points[0].get("ref_width", image.shape[1])
                ref_h = template.anchor_points[0].get("ref_height", image.shape[0])
                aligned = self.perspective_transform(image, src_points, (int(ref_w), int(ref_h)))
                if aligned is not None:
                    return aligned
            except (KeyError, ValueError, IndexError):
                pass
        return image

    def crop_field(
        self,
        image: np.ndarray,
        bbox: BoundingBox,
        padding: int = 5
    ) -> np.ndarray:
        h, w = image.shape[:2]
        x = max(0, bbox.x - padding)
        y = max(0, bbox.y - padding)
        x2 = min(w, bbox.x + bbox.width + padding)
        y2 = min(h, bbox.y + bbox.height + padding)
        return image[y:y2, x:x2]

    def preprocess(
        self,
        image_path: str,
        template: Optional[TemplateDefinition] = None,
        extract_fields: bool = True
    ) -> PreprocessResult:
        result = PreprocessResult(original_path=image_path)
        try:
            original = self.load_image(image_path)
            result.pages = [original]
            result.metadata["original_shape"] = list(original.shape)
            result.metadata["original_dtype"] = str(original.dtype)

            aligned = self.align_to_template(original, template) if template else original
            if template:
                skew_angle = self.detect_skew_angle(aligned)
                aligned = self.deskew(aligned, skew_angle)
                result.metadata["skew_angle"] = skew_angle
            result.aligned_pages = [aligned]

            denoised = self.denoise(aligned)
            result.denoised_pages = [denoised]

            binarized = self.binarize(denoised)
            result.binarized_pages = [binarized]

            if extract_fields and template:
                self._extract_field_images(result, template, binarized)

            result.success = True
        except Exception as e:
            result.success = False
            result.error_message = str(e)

        return result

    def _extract_field_images(
        self,
        result: PreprocessResult,
        template: TemplateDefinition,
        processed_image: np.ndarray
    ) -> None:
        for field_def in template.fields:
            if field_def.bbox.page >= len(result.binarized_pages):
                page_img = result.get_processed_page(0)
            else:
                page_img = result.get_processed_page(field_def.bbox.page)
            if page_img is None:
                continue

            cropped = self.crop_field(page_img, field_def.bbox)
            if cropped.size > 0:
                result.field_images.append(FieldImage(
                    field_name=field_def.name,
                    image=cropped,
                    bbox=field_def.bbox.to_tuple(),
                    page=field_def.bbox.page,
                ))
