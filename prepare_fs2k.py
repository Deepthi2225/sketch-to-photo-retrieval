import os
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

FS2K_ROOT = Path('data/FS2K')
OUTPUT_ROOT = Path('data/FS2K_reorganized')
IMAGE_SIZE = (160, 160)

def check_fs2k_exists():
    required = [
        FS2K_ROOT / 'photo' / 'photo1',
        FS2K_ROOT / 'photo' / 'photo2',
        FS2K_ROOT / 'photo' / 'photo3',
        FS2K_ROOT / 'sketch' / 'sketch1',
        FS2K_ROOT / 'sketch' / 'sketch2',
        FS2K_ROOT / 'sketch' / 'sketch3',
        FS2K_ROOT / 'anno_train.json',
        FS2K_ROOT / 'anno_test.json',
    ]
    print('Checking FS2K dataset...')
    all_ok = True
    for path in required:
        if path.exists():
            print(f'  ✅ Found: {path}')
        else:
            print(f'  ❌ Missing: {path}')
            all_ok = False
    return all_ok

def resize_and_save(src_path, dst_path):
    try:
        img = Image.open(src_path).convert('RGB')
        img = img.resize(IMAGE_SIZE, Image.LANCZOS)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst_path, quality=95)
        return True
    except Exception as e:
        print(f'  ERROR: {src_path} -> {e}')
        return False

def load_annotations(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    print(f'  Loaded {len(data)} entries from {json_path.name}')
    return data

def get_paths(anno):
    image_name = anno['image_name']
    style = anno['style']

    # Photo path
    photo_path = FS2K_ROOT / 'photo' / (image_name + '.jpg')

    sketch_folder = f'sketch{style + 1}'
    sketch_dir = FS2K_ROOT / 'sketch' / sketch_folder

    if style == 1:
        # Skip style 1 - cannot reliably map
        # sketch2 numbering to photo1 numbering
        return photo_path, None
    else:
        filename = Path(image_name).name
        sketch_name = filename.replace('image', 'sketch')
        sketch_path = sketch_dir / (sketch_name + '.jpg')
        return photo_path, sketch_path


def get_valid_entries(annotations, max_count=None):
    valid = []
    for anno in annotations:
        photo_path, sketch_path = get_paths(anno)
        if sketch_path is None:
            continue
        if photo_path.exists() and sketch_path.exists():
            valid.append(anno)
            if max_count and len(valid) >= max_count:
                break
    return valid

def reorganize_split(annotations, split_name):
    photos_dir = OUTPUT_ROOT / split_name / 'photos'
    sketches_dir = OUTPUT_ROOT / split_name / 'sketches'
    photos_dir.mkdir(parents=True, exist_ok=True)
    sketches_dir.mkdir(parents=True, exist_ok=True)

    success = 0
    skipped = 0
    failed = 0

    for i, anno in enumerate(
        tqdm(annotations, desc=f'  {split_name}'),
        start=1
    ):
        photo_src, sketch_src = get_paths(anno)

        # Skip style 1 entries
        if sketch_src is None:
            skipped += 1
            continue

        if not photo_src.exists():
            failed += 1
            continue
        if not sketch_src.exists():
            failed += 1
            continue

        photo_dst = photos_dir / f'{i}.jpg'
        sketch_dst = sketches_dir / f'{i}.jpg'

        photo_ok = resize_and_save(photo_src, photo_dst)
        sketch_ok = resize_and_save(sketch_src, sketch_dst)

        if photo_ok and sketch_ok:
            success += 1
        else:
            photo_dst.unlink(missing_ok=True)
            sketch_dst.unlink(missing_ok=True)
            failed += 1

            print(f'  {split_name}: {success} saved, {skipped} skipped (style1), {failed} failed')
    return success

def verify_output():
    print('\nVerifying output...')
    all_ok = True
    for split in ['train', 'test', 'display']:
        photos = list(
            (OUTPUT_ROOT / split / 'photos').glob('*.jpg')
        )
        sketches = list(
            (OUTPUT_ROOT / split / 'sketches').glob('*.jpg')
        )
        status = '✅' if len(photos) == len(sketches) else '❌'
        print(
            f'  {status} {split}: '
            f'{len(photos)} photos, '
            f'{len(sketches)} sketches'
        )
        if len(photos) != len(sketches):
            all_ok = False
    return all_ok

def main():
    print('=' * 50)
    print('FS2K Dataset Reorganization')
    print('=' * 50)

    # Step 1 - Check dataset exists
    if not check_fs2k_exists():
        print('\n❌ FS2K dataset incomplete.')
        print('Please download from:')
        print('https://github.com/DengPingFan/FS2K')
        print('Extract to: data/FS2K/')
        return

    print('\n✅ FS2K dataset found!')

    # Step 2 - Load annotations
    print('\nLoading annotations...')
    train_anno = load_annotations(
        FS2K_ROOT / 'anno_train.json'
    )
    test_anno = load_annotations(
        FS2K_ROOT / 'anno_test.json'
    )

    # Step 3 - Split into train/test/display using only valid pairs
    valid_test = get_valid_entries(test_anno)
    display_anno = valid_test[:62]
    test_anno_clean = valid_test[62:]

    print(f'\nSplit plan:')
    print(f'  Train:   {len(train_anno)} pairs')
    print(f'  Test:    {len(test_anno_clean)} pairs')
    print(f'  Display: {len(display_anno)} pairs')
    total = (
        len(train_anno) + 
        len(test_anno_clean) + 
        len(display_anno)
    )
    print(f'  Total:   {total} pairs')

    # Step 4 - Reorganize all splits
    print('\nReorganizing dataset...')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    train_count = reorganize_split(train_anno, 'train')
    test_count = reorganize_split(test_anno_clean, 'test')
    display_count = reorganize_split(display_anno, 'display')

    # Step 5 - Final summary
    print('\n' + '=' * 50)
    print('Done!')
    print('=' * 50)
    print(f'  Train:   {train_count} pairs')
    print(f'  Test:    {test_count} pairs')
    print(f'  Display: {display_count} pairs')
    print(f'  Total:   {train_count + test_count + display_count}')
    print(f'  Saved to: {OUTPUT_ROOT}')

    # Step 6 - Verify
    all_ok = verify_output()

    if all_ok:
        print('\n✅ FS2K is ready for training!')
        print('\nNext steps:')
        print('  python gallery.py --split test')
        print('  python train.py --dataset FS2K --epochs 20')
    else:
        print('\n❌ Issues found - check errors above')

if __name__ == '__main__':
    main()
