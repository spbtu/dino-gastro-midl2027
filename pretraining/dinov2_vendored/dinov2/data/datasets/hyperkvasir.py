# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
#
# HyperKvasir dataset for the continued SSL training (added by us).
# Based on cell_dino/hpafov.py. Reads the list of preprocessed images, no labels.

import csv
import os
from typing import Any, Callable, Optional, Tuple

from .extended import ExtendedVisionDataset


class HyperKvasir(ExtendedVisionDataset):
    """
    root: folder with images/<image_id>.jpg (output of preprocessing/01 and 02)
    extra: path to train_deduped.txt (one "images/<id>.jpg" per line)
    exclusion_boxes_csv: the overlay boxes from preprocessing/common.py,
                         the crops should avoid them (see hyperkvasir_augmentations.py)
    """

    def __init__(
        self,
        *,
        root: str,
        extra: str,
        exclusion_boxes_csv: Optional[str] = None,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(root, transforms, transform, target_transform, **kwargs)

        with open(extra) as f:
            self._image_relpaths = [line.strip() for line in f if line.strip()]

        self._exclusion_boxes = {}
        if exclusion_boxes_csv is not None and os.path.isfile(exclusion_boxes_csv):
            with open(exclusion_boxes_csv) as f:
                for row in csv.DictReader(f):
                    self._exclusion_boxes.setdefault(row["image_id"], []).append(
                        (int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"]))
                    )

    def _image_id(self, index: int) -> str:
        # images/<id>.jpg -> <id>
        return os.path.splitext(os.path.basename(self._image_relpaths[index]))[0]

    def get_image_data(self, index: int) -> bytes:
        full_path = os.path.join(self.root, self._image_relpaths[index])
        with open(full_path, mode="rb") as f:
            return f.read()

    def get_exclusion_boxes(self, index: int):
        """Returns the overlay boxes (x, y, w, h) of the image, or [] if there are none."""
        return self._exclusion_boxes.get(self._image_id(index), [])

    def get_target(self, index: int) -> Any:
        # no labels for SSL
        return 0

    def get_targets(self):
        return None

    def __len__(self) -> int:
        return len(self._image_relpaths)

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        # I override __getitem__ so I can give the exclusion boxes to the transform.
        # The default one only passes (image, target).
        # NOTE: use self.transform (not self.transforms), make_dataset() passes
        # transform= and target_transform= separately
        image_data = self.get_image_data(index)
        image = self._image_decoder_class(image_data, **self._decoder_params).decode()
        boxes = self.get_exclusion_boxes(index)

        target = self.get_target(index)
        if self.target_transform is not None:
            target = self.target_transform(target)

        if self.transform is not None:
            if getattr(self.transform, "accepts_exclusion_boxes", False):
                image = self.transform(image, exclusion_boxes=boxes)
            else:
                image = self.transform(image)

        return image, target
