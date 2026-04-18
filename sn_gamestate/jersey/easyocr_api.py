import pandas as pd
import torch
import easyocr
import logging
import re

from tracklab.utils.collate import default_collate, Unbatchable
from tracklab.pipeline.detectionlevel_module import DetectionLevelModule

log = logging.getLogger(__name__)


class EasyOCR(DetectionLevelModule):
    input_columns = []
    output_columns = ["jersey_number_detection", "jersey_number_confidence"]
    collate_fn = default_collate

    def __init__(self, cfg, device, batch_size, tracking_dataset=None):
        super().__init__(batch_size=batch_size)
        self.reader = easyocr.Reader(['en'], gpu=True)
        self.cfg = cfg
        # Avoid oversubscribed OCR workers that can hang with GPU + multiprocessing.
        self.num_workers = int(getattr(tracking_dataset, "num_cores", 0) or 0)

    def no_jersey_number(self):
        return [None, 0.0]

    def parse_jersey_number(self, text):
        if text is None:
            return None
        digits = "".join(re.findall(r"\d+", str(text)))
        if not digits:
            return None
        # Jerseys are typically 1-2 digits in this pipeline context.
        return digits[:2]

    @torch.no_grad()
    def preprocess(self, image, detection: pd.Series, metadata: pd.Series):
        l, t, r, b = detection.bbox.ltrb(
            image_shape=(image.shape[1], image.shape[0]), rounded=True
        )
        crop = image[t:b, l:r]
        crop = Unbatchable([crop])
        batch = {
            "img": crop,
        }

        return batch

    @torch.no_grad()
    def process(self, batch, detections: pd.DataFrame, metadatas: pd.DataFrame):
        jersey_number_detection = []
        jersey_number_confidence = []
        images_np = [img.cpu().numpy() for img in batch['img']]
        if self.batch_size == 1:
            for img in batch['img']:
                img_np = img.cpu().numpy()
                result = self.reader.readtext(img_np, **self.cfg)
                if result == []:
                    jn = self.no_jersey_number()
                else:
                    result = result[0]  # only take the first result (highest confidence)
                    parsed = self.parse_jersey_number(result[1])
                    jn = [parsed, float(result[2])] if parsed is not None else self.no_jersey_number()

                jersey_number_detection.append(jn[0])
                jersey_number_confidence.append(jn[1])
        else:
            results = self.reader.readtext_batched(images_np, n_width=64, n_height=128,
                                                   workers=self.num_workers, **self.cfg)
            for result in results:
                if result == []:
                    jn = self.no_jersey_number()
                else:
                    result = result[0]  # only take the first result (highest confidence)
                    parsed = self.parse_jersey_number(result[1])
                    jn = [parsed, float(result[2])] if parsed is not None else self.no_jersey_number()

                jersey_number_detection.append(jn[0])
                jersey_number_confidence.append(jn[1])

        detections['jersey_number_detection'] = jersey_number_detection
        detections['jersey_number_confidence'] = jersey_number_confidence

        return detections
