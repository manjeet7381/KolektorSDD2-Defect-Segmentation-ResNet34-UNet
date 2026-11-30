
from pathlib import Path
import random
import shutil
import re
import sys

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATASET = PROJECT_ROOT / "KolektorSDD2"
TRAIN_SOURCE = RAW_DATASET / "train"
TEST_SOURCE = RAW_DATASET / "test"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_RATIO = 0.85
RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg",
    ".bmp", ".tif", ".tiff"
}


# ============================================================
# HANDLE WINDOWS COPY SUFFIXES
# ============================================================

def remove_copy_suffix(stem):
    """
    Examples:
        10301 (copy)    -> 10301
        10301 (copy 2)  -> 10301
        10301           -> 10301
    """

    return re.sub(
        r" \(copy(?: \d+)?\)$",
        "",
        stem,
        flags=re.IGNORECASE
    )


def is_copy_file(path):
    return remove_copy_suffix(path.stem) != path.stem


# ============================================================
# FIND IMAGE-MASK PAIRS
# ============================================================

def find_pairs(folder):

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

    files = sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    # Group original and copied files by their normalized names.
    image_candidates = {}
    mask_candidates = {}

    for path in files:

        normalized_stem = remove_copy_suffix(path.stem)

        # A mask is identified by _GT after removing copy suffix.
        if normalized_stem.endswith("_GT"):

            original_stem = normalized_stem[:-3]
            key = (path.parent, original_stem)

            mask_candidates.setdefault(key, []).append(path)

        else:

            key = (path.parent, normalized_stem)

            image_candidates.setdefault(key, []).append(path)

    pairs = []
    missing_masks = []
    orphan_masks = []
    duplicate_files_ignored = 0

    # Prefer original files over files containing (copy).
    def candidate_priority(path):
        return (
            1 if is_copy_file(path) else 0,
            path.name.lower()
        )

    all_image_keys = set(image_candidates)
    all_mask_keys = set(mask_candidates)

    # Find valid image-mask pairs.
    for key in sorted(
        all_image_keys,
        key=lambda item: (str(item[0]), item[1])
    ):

        images = image_candidates[key]
        masks = mask_candidates.get(key, [])

        if not masks:
            missing_masks.extend(images)
            continue

        # Prefer original image and mask.
        selected_image = sorted(
            images,
            key=candidate_priority
        )[0]

        selected_mask = sorted(
            masks,
            key=candidate_priority
        )[0]

        pairs.append((selected_image, selected_mask))

        # Count duplicate original/copy files ignored.
        duplicate_files_ignored += (
            len(images) - 1
        )

        duplicate_files_ignored += (
            len(masks) - 1
        )

    # Find masks without corresponding images.
    for key in all_mask_keys - all_image_keys:
        orphan_masks.extend(mask_candidates[key])

    return (
        pairs,
        missing_masks,
        orphan_masks,
        duplicate_files_ignored
    )


# ============================================================
# INSPECT DATASET
# ============================================================

def inspect_dataset(folder, split_name):

    print(f"\nInspecting: {split_name}")
    print("-" * 65)

    (
        pairs,
        missing_masks,
        orphan_masks,
        duplicates
    ) = find_pairs(folder)

    print("Valid image-mask pairs :", len(pairs))
    print("Images without masks   :", len(missing_masks))
    print("Masks without images   :", len(orphan_masks))
    print("Duplicate files ignored:", duplicates)

    if missing_masks:

        print("\nImages without masks:")

        for path in missing_masks[:10]:
            print("  ", path.name)

    if orphan_masks:

        print("\nMasks without images:")

        for path in orphan_masks[:10]:
            print("  ", path.name)

    if missing_masks or orphan_masks:

        raise RuntimeError(
            f"Invalid image-mask pairing detected in {split_name}. "
            "Please inspect the files listed above."
        )

    print(f"\n{split_name} inspection successful.")

    return pairs


# ============================================================
# VALIDATE OUTPUT FILENAMES
# ============================================================

def validate_output_names(pairs, split_name):

    filenames = set()

    for image, mask in pairs:

        output_name = image.name

        if output_name in filenames:

            raise RuntimeError(
                f"Duplicate output filename in {split_name}: "
                f"{output_name}"
            )

        filenames.add(output_name)

    print(f"{split_name}: output filenames validated.")


# ============================================================
# CLEAN PROCESSED DATASET
# ============================================================

def clean_output():

    print("\nCleaning old processed folders...")

    for split_name in ["train", "val", "test"]:

        split_dir = OUTPUT_DIR / split_name

        if split_dir.exists():
            shutil.rmtree(split_dir)

        (split_dir / "images").mkdir(
            parents=True,
            exist_ok=True
        )

        (split_dir / "masks").mkdir(
            parents=True,
            exist_ok=True
        )

    print("Processed folders recreated successfully.")


# ============================================================
# COPY IMAGE-MASK PAIRS
# ============================================================

def copy_pairs(pairs, split_name):

    image_dir = OUTPUT_DIR / split_name / "images"
    mask_dir = OUTPUT_DIR / split_name / "masks"

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    for image, mask in pairs:

        # Copy image using its selected source filename.
        shutil.copy2(
            image,
            image_dir / image.name
        )

        # Save mask with exactly the same filename as image.
        # Example:
        # images/10301.png
        # masks/10301.png

        shutil.copy2(
            mask,
            mask_dir / image.name
        )

    print(
        f"{split_name.upper():12}: "
        f"{len(pairs)} image-mask pairs copied"
    )


# ============================================================
# VERIFY PROCESSED DATASET
# ============================================================

def verify_processed_dataset():

    print("\nVERIFYING PROCESSED DATASET")
    print("=" * 65)

    total_pairs = 0

    for split_name in ["train", "val", "test"]:

        image_dir = OUTPUT_DIR / split_name / "images"
        mask_dir = OUTPUT_DIR / split_name / "masks"

        images = {
            p.name for p in image_dir.iterdir()
            if p.is_file()
        }

        masks = {
            p.name for p in mask_dir.iterdir()
            if p.is_file()
        }

        missing_masks = images - masks
        missing_images = masks - images

        if missing_masks or missing_images:

            raise RuntimeError(
                f"Verification failed for {split_name}.\n"
                f"Missing masks: {len(missing_masks)}\n"
                f"Missing images: {len(missing_images)}"
            )

        print(
            f"{split_name.upper():12}: "
            f"{len(images)} images | {len(masks)} masks"
        )

        total_pairs += len(images)

    print("-" * 65)
    print("Total processed pairs:", total_pairs)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("KOLEKTORSDD2 DATASET PREPARATION")
    print("RESNET34 U-NET DEFECT SEGMENTATION")
    print("=" * 65)

    print("\nProject root :", PROJECT_ROOT)
    print("Raw dataset  :", RAW_DATASET)
    print("Output       :", OUTPUT_DIR)

    # STEP 1: Check dataset directories.

    if not RAW_DATASET.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATASET}"
        )

    # STEP 2: Inspect original training dataset.

    train_pairs = inspect_dataset(
        TRAIN_SOURCE,
        "TRAIN"
    )

    # STEP 3: Inspect official test dataset.

    test_pairs = inspect_dataset(
        TEST_SOURCE,
        "TEST"
    )

    if not train_pairs or not test_pairs:
        raise RuntimeError(
            "Training or test dataset is empty."
        )

    # STEP 4: Split training data into train and validation.

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(train_pairs)

    split_index = int(
        len(train_pairs) * TRAIN_RATIO
    )

    training_data = train_pairs[:split_index]
    validation_data = train_pairs[split_index:]

    print("\nDATASET SPLIT SUMMARY")
    print("=" * 65)

    print("Total original train pairs:", len(train_pairs))
    print("Training pairs            :", len(training_data))
    print("Validation pairs          :", len(validation_data))
    print("Official test pairs        :", len(test_pairs))

    # STEP 5: Validate filenames before copying.

    validate_output_names(training_data, "TRAIN")
    validate_output_names(validation_data, "VALIDATION")
    validate_output_names(test_pairs, "TEST")

    # STEP 6: Clean only generated processed folders.

    clean_output()

    # STEP 7: Copy all datasets.

    print("\nCOPYING DATASET")
    print("-" * 65)

    copy_pairs(training_data, "train")
    copy_pairs(validation_data, "val")
    copy_pairs(test_pairs, "test")

    # STEP 8: Verify copied files.

    verify_processed_dataset()

    print("\n" + "=" * 65)
    print("DATASET PREPARATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nProcessed dataset:", OUTPUT_DIR)

    print("\nNext command:")
    print("python scripts\\train.py")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nERROR:", error)
        sys.exit(1)
