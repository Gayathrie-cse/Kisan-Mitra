# split_dataset.py
import os, shutil, argparse
from sklearn.model_selection import train_test_split

def ensure_dir(p): 
    os.makedirs(p, exist_ok=True)

def split_class(src_class_dir, dst_root, train_ratio, val_ratio, test_ratio, seed=42):
    imgs = [f for f in os.listdir(src_class_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    n = len(imgs)
    
    if n == 0:
        return [], [], []
    
    if n < 5:
        print(f"⚠️ Warning: class '{os.path.basename(src_class_dir)}' has only {n} images. Train/val/test split may be very small.")
    
    # Handle tiny classes
    if n == 1:
        train = imgs
        val = []
        test = []
        return train, val, test
    if n == 2:
        train = imgs[:1]
        val = imgs[1:]  # ensure val folder has 1 image
        test = []       # test empty
        return train, val, test

    # Regular splitting
    test_size = max(1, round(n * test_ratio))
    train_and_temp, test = train_test_split(imgs, test_size=test_size, random_state=seed)
    
    n_train_temp = len(train_and_temp)
    val_size = max(1, round(n_train_temp * (val_ratio / (train_ratio + val_ratio))))
    if n_train_temp <= val_size:
        val_size = 1

    train, val = train_test_split(train_and_temp, test_size=val_size, random_state=seed)
    
    return train, val, test

def copy_files(list_files, src_dir, dst_dir):
    ensure_dir(dst_dir)
    for f in list_files:
        shutil.copy2(os.path.join(src_dir,f), os.path.join(dst_dir,f))

def main(args):
    classes = [d for d in os.listdir(args.input_dir) if os.path.isdir(os.path.join(args.input_dir,d))]
    for cls in classes:
        src = os.path.join(args.input_dir, cls)
        train, val, test = split_class(src, args.output_dir, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
        copy_files(train, src, os.path.join(args.output_dir,'train',cls))
        copy_files(val, src, os.path.join(args.output_dir,'val',cls))
        copy_files(test, src, os.path.join(args.output_dir,'test',cls))
        print(f"[{cls}] train={len(train)} val={len(val)} test={len(test)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)      # data/raw
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
