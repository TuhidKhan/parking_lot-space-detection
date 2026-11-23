import os
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path

# Mapping of labels to integer IDs for YOLO
CLASS_MAPPING = {
    "free_parking_space": 0,
    "not_free_parking_space": 1,
    "partially_free_parking_space": 2
}

def convert_polygon_to_yolo_bbox(points_str, img_w, img_h):
    """
    Converts CVAT polygon points string 'x1,y1;x2,y2;...'
    to normalized YOLO format: (x_center, y_center, width, height)
    """
    pts = points_str.strip().split(';')
    x_coords = []
    y_coords = []
    for pt in pts:
        if not pt.strip():
            continue
        x, y = map(float, pt.split(','))
        x_coords.append(x)
        y_coords.append(y)

    # Calculate bounding box bounds
    xmin = max(0.0, min(x_coords))
    xmax = min(float(img_w), max(x_coords))
    ymin = max(0.0, min(y_coords))
    ymax = min(float(img_h), max(y_coords))

    # Calculate YOLO center and dimensions (normalized between 0 and 1)
    x_center = ((xmin + xmax) / 2.0) / img_w
    y_center = ((ymin + ymax) / 2.0) / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h

    # Clip to [0, 1] for safety
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    width = max(0.0, min(1.0, width))
    height = max(0.0, min(1.0, height))

    return x_center, y_center, width, height

def build_yolo_dataset(raw_dir="Dataset_2", output_dir="dataset", train_ratio=0.8, seed=42):
    random.seed(seed)
    
    xml_path = os.path.join(raw_dir, "annotations.xml")
    images_dir = os.path.join(raw_dir, "images")

    # Define target YOLO directories
    train_img_dir = os.path.join(output_dir, "images", "train")
    val_img_dir = os.path.join(output_dir, "images", "val")
    train_lbl_dir = os.path.join(output_dir, "labels", "train")
    val_lbl_dir = os.path.join(output_dir, "labels", "val")

    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        os.makedirs(d, exist_ok=True)

    # Parse CVAT XML
    print(f"Parsing annotations from {xml_path}...")
    tree = ET.parse(xml_path)
    root = tree.getroot()

    xml_images = root.findall('image')
    image_names = [img.attrib['name'] for img in xml_images]
    
    # Shuffle for random train/val split
    random.shuffle(image_names)
    split_idx = int(len(image_names) * train_ratio)
    train_names = set(image_names[:split_idx])
    val_names = set(image_names[split_idx:])

    print(f"Total images: {len(image_names)} (Train: {len(train_names)}, Val: {len(val_names)})")

    # Image mapping dictionary for fast lookup
    image_elem_map = {img.attrib['name']: img for img in xml_images}

    for name in image_names:
        img_elem = image_elem_map[name]
        img_w = float(img_elem.attrib['width'])
        img_h = float(img_elem.attrib['height'])

        # Determine split
        is_train = name in train_names
        target_img_dir = train_img_dir if is_train else val_img_dir
        target_lbl_dir = train_lbl_dir if is_train else val_lbl_dir

        # Base file name e.g. "0.png" -> "0"
        base_name = os.path.basename(name)
        stem_name = os.path.splitext(base_name)[0]

        # Copy image file
        src_img_path = os.path.join(raw_dir, name)
        dst_img_path = os.path.join(target_img_dir, base_name)
        if os.path.exists(src_img_path):
            shutil.copy2(src_img_path, dst_img_path)
        else:
            print(f"Warning: Image file not found: {src_img_path}")
            continue

        # Extract polygons and write YOLO format labels
        label_lines = []
        for poly in img_elem.findall('polygon'):
            label_name = poly.attrib.get('label')
            if label_name in CLASS_MAPPING:
                class_id = CLASS_MAPPING[label_name]
                points_str = poly.attrib.get('points')
                xc, yc, w, h = convert_polygon_to_yolo_bbox(points_str, img_w, img_h)
                label_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        # Write label .txt file
        dst_lbl_path = os.path.join(target_lbl_dir, f"{stem_name}.txt")
        with open(dst_lbl_path, "w") as f:
            f.write("\n".join(label_lines) + "\n")

    # Generate data.yaml with clean unix-style paths for YOLO
    abs_output_dir = os.path.abspath(output_dir).replace('\\', '/')
    yaml_content = f"""path: {abs_output_dir}
train: images/train
val: images/val

names:
  0: free_parking_space
  1: not_free_parking_space
  2: partially_free_parking_space
"""
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"Successfully generated YOLO dataset in '{output_dir}'!")
    print(f"data.yaml created at: {yaml_path}")

if __name__ == "__main__":
    build_yolo_dataset()
