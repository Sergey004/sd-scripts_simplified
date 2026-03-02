# -*- coding: utf-8 -*-
import os
import argparse
import time
import sys
import shutil
# Импорт общих утилит
try:
    import common_utils
except ImportError:
    print("[X] CRITICAL ERROR: common_utils.py not found.", file=sys.stderr); sys.exit(1)

# Импорты fiftyone и sklearn обернуты в try-except
try:
    import fiftyone as fo
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("[!] Error: fiftyone or numpy or scikit-learn not found.", file=sys.stderr)
    print("[-] Please ensure the venv is active and dependencies installed.", file=sys.stderr)
    fo = None

def get_deletion_list(dataset, samples_to_tag_delete):
    """Возвращает список файлов (путей) для удаления."""
    files_to_delete = []
    for sample in dataset:
        if sample.id in samples_to_tag_delete:
            files_to_delete.append(sample.filepath)
    return files_to_delete


def confirm_and_delete(files_to_delete, delete_mode="safe", dry_run=False):
    """Запрашивает подтверждение и удаляет/переименовывает файлы.

    delete_mode:
        - "safe"   = переименовать в _delete (можно восстановить)
        - "hard"   = полное удаление os.remove()
        - "trash"  = переместить в папку trash/

    dry_run=True = только показать список без удаления
    """
    if not files_to_delete:
        print("[*] No files to delete.")
        return 0

    print(f"\n{'[DRY RUN] ' if dry_run else ''}Found {len(files_to_delete)} files to delete:")
    for i, filepath in enumerate(files_to_delete[:15]):
        print(f"  {i+1}. {os.path.basename(filepath)}")
    if len(files_to_delete) > 15:
        print(f"  ... and {len(files_to_delete) - 15} more")

    if dry_run:
        print(f"\n[*] DRY RUN: {len(files_to_delete)} files would be affected.")
        return 0

    print("\n[!] WARNING: This action cannot be undone (except safe mode)!")
    print(f"[?] Delete mode: {delete_mode}")
    confirm = input("[?] Type 'DELETE' to confirm: ")

    if confirm != "DELETE":
        print("[*] Deletion cancelled.")
        return 0

    deleted_count = 0
    trash_folder = None

    if delete_mode == "trash":
        base_dir = os.path.dirname(files_to_delete[0]) if files_to_delete else "."
        trash_folder = os.path.join(base_dir, "trash")
        os.makedirs(trash_folder, exist_ok=True)
        print(f"[*] Using trash folder: {trash_folder}")

    for filepath in files_to_delete:
        if not os.path.exists(filepath):
            continue
        try:
            if delete_mode == "safe":
                new_path = filepath + "_delete"
                os.rename(filepath, new_path)
                print(f" [*] Renamed: {os.path.basename(filepath)} -> {os.path.basename(new_path)}")
            elif delete_mode == "trash":
                filename = os.path.basename(filepath)
                new_path = os.path.join(trash_folder, filename)
                shutil.move(filepath, new_path)
                print(f" [*] Moved to trash: {filename}")
            else:
                os.remove(filepath)
                print(f" [*] Deleted: {os.path.basename(filepath)}")
            deleted_count += 1
        except Exception as e:
            print(f" [!] Error processing {os.path.basename(filepath)}: {e}")

    print(f"\n[+] Processed {deleted_count}/{len(files_to_delete)} files.")
    return deleted_count


# --- Функция дедупликации ---
def detect_duplicates(images_folder, threshold=0.985):
    """Обнаруживает дубликаты с помощью FiftyOne."""
    print("\n--- Duplicate Detection ---")
    if fo is None: print("[!] FiftyOne library not available. Skipping."); return
    if not os.path.isdir(images_folder): print(f"[!] Image directory not found: {images_folder}. Skipping.", file=sys.stderr); return

    try:
        # Используем утилиту для подсчета и проверки
        image_count = common_utils.get_image_count(images_folder)
        if image_count < 2: print("[!] Less than 2 images found. Skipping."); return
        # Получаем список файлов для fiftyone
        image_files = [os.path.join(images_folder, f) for f in os.listdir(images_folder) if f.lower().endswith(common_utils.SUPPORTED_IMG_TYPES)]

    except OSError as e: print(f"[!] Error accessing image directory {images_folder}: {e}. Skipping.", file=sys.stderr); return

    dataset = None; dataset_name = f"dedupe_check_{os.path.basename(images_folder)}_{int(time.time())}"
    try:
        if fo.dataset_exists(dataset_name): print(f"[*] Deleting existing temp dataset: {dataset_name}"); fo.delete_dataset(dataset_name)
        print(f"[*] Creating temp FiftyOne dataset: {dataset_name}")
        dataset = fo.Dataset(name=dataset_name, persistent=False); dataset.add_images(image_files)

        print("[*] Computing embeddings (may download CLIP model)...")
        model = fo.zoo.load_zoo_model("clip-vit-base32-torch")
        embeddings = dataset.compute_embeddings(model, batch_size=32)

        print("[*] Calculating similarity matrix..."); similarity_matrix = cosine_similarity(embeddings); np.fill_diagonal(similarity_matrix, 0)

        print(f"[*] Finding duplicates with threshold > {threshold}...")
        id_map = [s.id for s in dataset.select_fields(["id"])]; samples_to_tag_delete = set(); samples_to_tag_duplicate = set()
        for idx, sample in enumerate(dataset):
            if sample.id not in samples_to_tag_delete:
                dup_indices = np.where(similarity_matrix[idx] > threshold)[0]; has_valid_duplicates = False
                for dup_idx in dup_indices:
                    dup_id = id_map[dup_idx]
                    if dup_id != sample.id and dup_id not in samples_to_tag_delete: samples_to_tag_delete.add(dup_id); has_valid_duplicates = True
                if has_valid_duplicates: samples_to_tag_duplicate.add(sample.id)

        delete_count = 0; duplicate_count = 0
        if samples_to_tag_delete or samples_to_tag_duplicate:
            print("[*] Applying tags..."); 
            with fo.ProgressBar() as pb:
                for sample in pb(dataset):
                    tagged = False
                    if sample.id in samples_to_tag_delete: sample.tags.append("delete"); delete_count += 1; tagged = True
                    elif sample.id in samples_to_tag_duplicate: sample.tags.append("has_duplicates"); duplicate_count += 1; tagged = True
                    if tagged: sample.save()
        else: print("[*] No duplicates found above threshold.")

        if delete_count > 0 or duplicate_count > 0:
            print(f"[+] Found {delete_count} duplicates to remove, {duplicate_count} images with duplicates.")
            files_to_delete = get_deletion_list(dataset, samples_to_tag_delete)
            confirm_and_delete(files_to_delete, delete_mode="safe")

    except ImportError: print("[!] FiftyOne/sklearn import failed again. Skipping.", file=sys.stderr)
    except Exception as e: print(f"[!] Error during duplicate detection: {e}", file=sys.stderr); import traceback; traceback.print_exc()
    finally:
        if dataset and fo.dataset_exists(dataset.name):
            try: fo.delete_dataset(dataset.name); print(f"[*] Deleted temp dataset '{dataset.name}'.")
            except Exception as e_del: print(f"[!] Error deleting temp dataset '{dataset.name}': {e_del}", file=sys.stderr)

# --- Парсер аргументов ---
def parse_arguments():
    parser = argparse.ArgumentParser(description="Step 2: Detect duplicate images using FiftyOne.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--project-name", type=str, required=True, help="Name of the project.")
    parser.add_argument("--base-dir", type=str, default=".", help="Base directory containing project folder.")
    parser.add_argument("--dedup-threshold", type=float, default=0.985, help="Similarity threshold for duplicates (0-1).")
    return parser.parse_args()

# --- Точка входа ---
if __name__ == "__main__":
    args = parse_arguments()
    base_dir = os.path.abspath(args.base_dir)
    project_dir = os.path.join(base_dir, args.project_name)
    images_folder = os.path.join(project_dir, "dataset")

    print("--- Step 2: Detect Duplicates ---")
    print(f"[*] Project: {args.project_name}")
    print(f"[*] Image Folder: {images_folder}")
    print(f"[*] Threshold: {args.dedup_threshold}")

    detect_duplicates(images_folder, args.dedup_threshold)
    print("\n--- Step 2 Finished ---")