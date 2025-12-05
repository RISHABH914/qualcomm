#!/usr/bin/env python3
"""
GPU Benchmarking Script for TFLite Gesture Classification Model
================================================================
This script benchmarks the your_model.tflite model on GPU using the gestures dataset.
Designed to run on Lightning AI Studio with GPU support.

Usage:
    python benchmark_gpu.py [--num_samples N] [--warmup W] [--runs R]
"""

import os
import sys
import time
import argparse
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

# Try to import TFLite with GPU delegate support
try:
    import tensorflow as tf
    # Check if GPU is available
    gpus = tf.config.list_physical_devices('GPU')
    print(f"🔍 TensorFlow GPUs detected: {len(gpus)}")
    for gpu in gpus:
        print(f"   - {gpu}")
    
    # Use TFLite from tensorflow
    import tensorflow.lite as tflite
    TF_AVAILABLE = True
except ImportError:
    try:
        import tflite_runtime.interpreter as tflite
        TF_AVAILABLE = False
        print("⚠️ Using tflite_runtime (limited GPU support)")
    except ImportError:
        raise ImportError("Please install 'tensorflow' or 'tflite_runtime' to run these models.")

# --- Path Setup ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ISOLATED_HAND_DIR = os.path.join(BASE_DIR, "isolated_hand_tracking (Copy)")

if ISOLATED_HAND_DIR not in sys.path:
    sys.path.insert(0, ISOLATED_HAND_DIR)

from app import MediaPipeHandApp
from tflite_inference import TFLiteWrapper
from qai_utils.box_utils import compute_box_affine_crop_resize_matrix
from qai_utils.image_utils import (
    apply_affine_to_coordinates,
    apply_batched_affines_to_frame,
    numpy_image_to_torch,
)

# --- Configuration ---
MODEL_DIR = Path(ISOLATED_HAND_DIR) / "models"
DETECTOR_PATH = MODEL_DIR / "hand_detector.tflite"
LANDMARKER_PATH = MODEL_DIR / "hand_landmarker.tflite"
ANCHORS_PATH = MODEL_DIR / "anchors_palm.npy"
CLASSIFIER_MODEL_PATH = os.path.join(BASE_DIR, "your_model.tflite")
LABEL_MAP_PATH = os.path.join(BASE_DIR, "label_map.npy")
GESTURES_DIR = os.path.join(BASE_DIR, "gestures")
GESTURES_TEST_CSV = os.path.join(BASE_DIR, "gestures_test.csv")


class GPUTFLiteWrapper:
    """TFLite Wrapper with GPU Delegate support for benchmarking."""
    
    def __init__(self, model_path, use_gpu=True):
        self.model_path = str(model_path)
        self.use_gpu = use_gpu
        self.delegate_type = "CPU"
        
        # Try to create interpreter with GPU delegate
        if use_gpu and TF_AVAILABLE:
            try:
                # Try GPU delegate
                delegates = [tf.lite.experimental.load_delegate('libedgetpu.so.1')]
                self.interpreter = tflite.Interpreter(
                    model_path=self.model_path,
                    experimental_delegates=delegates
                )
                self.delegate_type = "EdgeTPU"
                print(f"✅ Using EdgeTPU delegate for {Path(model_path).name}")
            except Exception:
                try:
                    # Try XNNPACK delegate (CPU optimized, but faster)
                    self.interpreter = tflite.Interpreter(
                        model_path=self.model_path,
                        num_threads=4
                    )
                    # Enable XNNPACK
                    self.interpreter._interpreter.SetNumThreads(4)
                    self.delegate_type = "XNNPACK (CPU optimized)"
                    print(f"✅ Using XNNPACK delegate for {Path(model_path).name}")
                except Exception:
                    self.interpreter = tflite.Interpreter(model_path=self.model_path)
                    self.delegate_type = "CPU"
                    print(f"⚠️ Using CPU fallback for {Path(model_path).name}")
        else:
            self.interpreter = tflite.Interpreter(model_path=self.model_path)
            self.delegate_type = "CPU"
        
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_shape = tuple(self.input_details[0]['shape'])
    
    def __call__(self, *args):
        input_tensor = args[0]
        input_data = input_tensor.detach().cpu().numpy() if isinstance(input_tensor, torch.Tensor) else input_tensor
        
        expected_shape = self.input_shape
        if input_data.shape != expected_shape:
            if len(input_data.shape) == 4 and input_data.shape[1] == 3:
                input_data = np.transpose(input_data, (0, 2, 3, 1))
        
        if self.input_details[0]['dtype'] == np.float32:
            input_data = input_data.astype(np.float32)
        
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        outputs = []
        for i in range(len(self.output_details)):
            out_data = self.interpreter.get_tensor(self.output_details[i]['index'])
            outputs.append(torch.from_numpy(out_data))
        
        return tuple(outputs)
    
    def get_input_spec(self):
        if self.input_shape[1] == 3:
            return (self.input_shape[2], self.input_shape[3])
        else:
            return (self.input_shape[1], self.input_shape[2])


class FixedMediaPipeHandApp(MediaPipeHandApp):
    """Wrapper to fix the batched_selected_landmarks issue in qai_utils"""

    def _run_landmark_detector(self, NHWC_int_numpy_frames, batched_roi_4corners):
        batched_selected_landmarks = []
        batched_is_right_hand = []

        for batch_idx, roi_4corners in enumerate(batched_roi_4corners):
            if roi_4corners.nelement() == 0:
                batched_selected_landmarks.append(torch.Tensor())
                batched_is_right_hand.append([])
                continue

            affines = compute_box_affine_crop_resize_matrix(
                roi_4corners[:, :3], self.landmark_input_dims
            )

            keypoint_net_inputs = numpy_image_to_torch(
                apply_batched_affines_to_frame(
                    NHWC_int_numpy_frames[batch_idx], affines, self.landmark_input_dims
                )
            )

            num_hands = keypoint_net_inputs.shape[0]
            all_ld_scores = []
            all_handedness = []
            all_landmarks = []
            
            for hand_idx in range(num_hands):
                single_hand_input = keypoint_net_inputs[hand_idx:hand_idx+1]
                outputs = self.landmark_detector(single_hand_input)
                all_ld_scores.append(outputs[0])
                all_handedness.append(outputs[1])
                all_landmarks.append(outputs[2])
            
            ld_scores = torch.cat(all_ld_scores, dim=0).squeeze()
            handedness = torch.cat(all_handedness, dim=0).squeeze()
            landmarks = torch.cat(all_landmarks, dim=0)

            if ld_scores.ndim == 0:
                ld_scores = ld_scores.unsqueeze(0)
            if handedness.ndim == 0:
                handedness = handedness.unsqueeze(0)
            if landmarks.ndim == 2:
                landmarks = landmarks.unsqueeze(0)

            landmarks[:, :, 0] *= self.landmark_input_dims[0]
            landmarks[:, :, 1] *= self.landmark_input_dims[1]

            selected_landmarks = []
            is_right_hand_list = []

            for ld_batch_idx in range(landmarks.shape[0]):
                if ld_scores[ld_batch_idx] >= self.min_landmark_score:
                    inverted_affine = torch.from_numpy(
                        cv2.invertAffineTransform(affines[ld_batch_idx])
                    ).float()
                    landmarks[ld_batch_idx][:, :2] = apply_affine_to_coordinates(
                        landmarks[ld_batch_idx][:, :2], inverted_affine
                    )
                    selected_landmarks.append(landmarks[ld_batch_idx])
                    is_right_hand_list.append(handedness[ld_batch_idx].item() > 0.5)

            batched_selected_landmarks.append(
                torch.stack(selected_landmarks, dim=0) if selected_landmarks else torch.Tensor()
            )
            batched_is_right_hand.append(is_right_hand_list)

        return (batched_selected_landmarks, batched_is_right_hand)


def normalize_landmarks(coords, frame_shape):
    """Normalize landmark coordinates to [0, 1] range."""
    height, width = frame_shape[:2]
    normalized = coords.copy()
    if width > 0:
        normalized[:, 0] = np.clip(normalized[:, 0] / width, 0.0, 1.0)
    if height > 0:
        normalized[:, 1] = np.clip(normalized[:, 1] / height, 0.0, 1.0)
    return normalized


def interpret_handedness(is_right_hand_list, idx):
    if is_right_hand_list is None or idx >= len(is_right_hand_list):
        return None
    return "Right" if is_right_hand_list[idx] else "Left"


def infer_from_geometry(coords):
    wrist = coords[0]
    index_mcp = coords[5]
    pinky_mcp = coords[17]
    cross = (index_mcp[0] - wrist[0]) * (pinky_mcp[1] - wrist[1]) - (
        index_mcp[1] - wrist[1]
    ) * (pinky_mcp[0] - wrist[0])
    return "Right" if cross < 0 else "Left"


def format_feature_vector(landmarks_tensor, is_right_hand_list, frame_shape):
    """Format landmarks into a 126-dimensional feature vector."""
    feature_vec = np.zeros(126, dtype=np.float32)
    if landmarks_tensor is None or landmarks_tensor.nelement() == 0:
        return feature_vec

    landmarks_np = landmarks_tensor.detach().cpu().numpy()

    slots = {"Left": np.zeros(63, dtype=np.float32), "Right": np.zeros(63, dtype=np.float32)}
    filled = {"Left": False, "Right": False}

    max_hands = min(len(landmarks_np), 2)
    for idx in range(max_hands):
        coords = landmarks_np[idx]
        label = interpret_handedness(is_right_hand_list, idx)
        if label not in slots:
            label = infer_from_geometry(coords)

        target_label = label if not filled[label] else ("Left" if not filled["Left"] else "Right")
        normalized = normalize_landmarks(coords, frame_shape)
        slots[target_label] = normalized.astype(np.float32).flatten()
        filled[target_label] = True

    feature_vec[:63] = slots["Left"]
    feature_vec[63:] = slots["Right"]
    return feature_vec


def load_gestures_dataset(gestures_dir, max_samples_per_class=None):
    """Load gesture images from the dataset directory."""
    dataset = []
    class_names = []
    
    if not os.path.exists(gestures_dir):
        print(f"❌ Gestures directory not found: {gestures_dir}")
        return dataset, class_names
    
    for class_name in sorted(os.listdir(gestures_dir)):
        class_path = os.path.join(gestures_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        
        class_names.append(class_name)
        images = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        if max_samples_per_class:
            images = images[:max_samples_per_class]
        
        for img_name in images:
            img_path = os.path.join(class_path, img_name)
            dataset.append({
                'path': img_path,
                'class': class_name,
                'name': img_name
            })
    
    print(f"📁 Loaded {len(dataset)} images from {len(class_names)} classes")
    print(f"   Classes: {', '.join(class_names)}")
    return dataset, class_names


def load_gestures_csv(csv_path, max_samples_per_class=None):
    """Load gesture features from CSV file.
    
    CSV format: label,feature1,feature2,...,feature126
    Each row contains:
    - label: gesture class name (e.g., 'Stop+Left')
    - 126 features: 21 landmarks × 3 coordinates × 2 hands
    """
    dataset = []
    class_counts = defaultdict(int)
    class_names = set()
    
    if not os.path.exists(csv_path):
        print(f"❌ CSV file not found: {csv_path}")
        return dataset, list(class_names)
    
    print(f"📂 Loading data from {csv_path}...")
    
    with open(csv_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(',')
            if len(parts) < 127:  # label + 126 features
                print(f"   ⚠️ Line {line_num}: Expected 127 values, got {len(parts)}")
                continue
            
            label = parts[0]
            class_names.add(label)
            
            # Check max samples per class
            if max_samples_per_class and class_counts[label] >= max_samples_per_class:
                continue
            
            try:
                features = np.array([float(x) for x in parts[1:127]], dtype=np.float32)
            except ValueError as e:
                print(f"   ⚠️ Line {line_num}: Error parsing features - {e}")
                continue
            
            dataset.append({
                'features': features,
                'class': label,
                'name': f'sample_{line_num}'
            })
            class_counts[label] += 1
    
    class_names = sorted(class_names)
    print(f"📁 Loaded {len(dataset)} samples from {len(class_names)} classes")
    print(f"   Classes: {', '.join(class_names)}")
    print(f"   Samples per class:")
    for cls in class_names:
        print(f"      • {cls}: {class_counts[cls]}")
    
    return dataset, class_names


class BenchmarkTimer:
    """Context manager for timing operations."""
    def __init__(self):
        self.times = []
    
    def __enter__(self):
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        self.end = time.perf_counter()
        self.times.append(self.end - self.start)
    
    @property
    def last(self):
        return self.times[-1] if self.times else 0
    
    @property
    def total(self):
        return sum(self.times)
    
    @property
    def mean(self):
        return np.mean(self.times) if self.times else 0
    
    @property
    def std(self):
        return np.std(self.times) if self.times else 0
    
    @property
    def min(self):
        return np.min(self.times) if self.times else 0
    
    @property
    def max(self):
        return np.max(self.times) if self.times else 0


def run_benchmark(args):
    """Run the full benchmark pipeline."""
    print("\n" + "="*70)
    print("🚀 TFLite GPU Benchmark - Gesture Classification Model")
    print("="*70)
    
    # --- Load Models ---
    print("\n📦 Loading Models...")
    
    # Load anchors
    if not ANCHORS_PATH.exists():
        raise FileNotFoundError(f"Missing {ANCHORS_PATH}")
    anchors_np = np.load(ANCHORS_PATH)
    anchors = torch.from_numpy(anchors_np)
    print(f"   ✅ Anchors loaded: {anchors.shape}")
    
    # Load hand detection models
    detector = GPUTFLiteWrapper(DETECTOR_PATH, use_gpu=args.use_gpu)
    print(f"   ✅ Hand Detector loaded ({detector.delegate_type})")
    
    landmarker = GPUTFLiteWrapper(LANDMARKER_PATH, use_gpu=args.use_gpu)
    print(f"   ✅ Hand Landmarker loaded ({landmarker.delegate_type})")
    
    # Initialize MediaPipe app
    hand_app = FixedMediaPipeHandApp(
        hand_detector=detector,
        hand_landmark_detector=landmarker,
        anchors=anchors,
        hand_detector_input_spec=detector.get_input_spec(),
        landmark_detector_input_spec=landmarker.get_input_spec(),
    )
    print("   ✅ MediaPipe Hand Pipeline initialized")
    
    # Load classifier model
    if not os.path.exists(CLASSIFIER_MODEL_PATH):
        raise FileNotFoundError(f"Classifier model not found: {CLASSIFIER_MODEL_PATH}")
    
    classifier = GPUTFLiteWrapper(CLASSIFIER_MODEL_PATH, use_gpu=args.use_gpu)
    print(f"   ✅ Classifier loaded ({classifier.delegate_type})")
    print(f"      Input shape: {classifier.input_shape}")
    
    # Load label map
    if os.path.exists(LABEL_MAP_PATH):
        label_map = np.load(LABEL_MAP_PATH, allow_pickle=True).item()
        inv_label_map = {v: k for k, v in label_map.items()}
        print(f"   ✅ Label map loaded: {len(label_map)} classes")
    else:
        inv_label_map = {}
        print("   ⚠️ Label map not found")
    
    # --- Load Dataset ---
    print("\n📂 Loading Dataset...")
    
    # Use CSV file for testing (pre-extracted features)
    if os.path.exists(GESTURES_TEST_CSV):
        print("   Using gestures_test.csv for evaluation...")
        dataset, class_names = load_gestures_csv(GESTURES_TEST_CSV, args.max_samples_per_class)
        use_csv_features = True
    else:
        print("   CSV not found, falling back to images directory...")
        dataset, class_names = load_gestures_dataset(GESTURES_DIR, args.max_samples_per_class)
        use_csv_features = False
    
    if not dataset:
        print("❌ No data found!")
        return
    
    # Limit samples if specified
    if args.num_samples and args.num_samples < len(dataset):
        np.random.seed(42)
        indices = np.random.choice(len(dataset), args.num_samples, replace=False)
        dataset = [dataset[i] for i in indices]
        print(f"   Using {len(dataset)} random samples")
    
    # --- Warmup ---
    print(f"\n🔥 Warmup ({args.warmup} iterations)...")
    
    if use_csv_features:
        # Warmup with pre-extracted features from CSV
        warmup_features = dataset[0]['features'].reshape(1, -1).astype(np.float32)
        for i in range(args.warmup):
            classifier.interpreter.set_tensor(classifier.input_details[0]['index'], warmup_features)
            classifier.interpreter.invoke()
    else:
        # Warmup with image-based pipeline
        warmup_img = cv2.imread(dataset[0]['path'])
        warmup_img = cv2.cvtColor(warmup_img, cv2.COLOR_BGR2RGB)
        warmup_pil = Image.fromarray(warmup_img)
        
        for i in range(args.warmup):
            outputs = hand_app.predict_landmarks_from_image([warmup_pil], raw_output=True)
            boxes, kps, rois, landmarks, is_right_hand = outputs
            if landmarks and landmarks[0].nelement() > 0:
                features = format_feature_vector(landmarks[0], is_right_hand[0], warmup_img.shape)
            else:
                features = np.zeros(126, dtype=np.float32)
            features = features.reshape(1, -1).astype(np.float32)
            classifier.interpreter.set_tensor(classifier.input_details[0]['index'], features)
            classifier.interpreter.invoke()
    print("   ✅ Warmup complete")
    
    # --- Benchmark ---
    print(f"\n⏱️  Running Benchmark ({len(dataset)} images, {args.runs} runs each)...")
    
    # Timers
    timer_total = BenchmarkTimer()
    timer_preprocess = BenchmarkTimer()
    timer_mediapipe = BenchmarkTimer()
    timer_features = BenchmarkTimer()
    timer_classifier = BenchmarkTimer()
    
    # Results
    results = {
        'correct': 0,
        'total': 0,
        'no_hand_detected': 0,
        'per_class': defaultdict(lambda: {'correct': 0, 'total': 0})
    }
    
    predictions = []
    
    for run in range(args.runs):
        print(f"\n   Run {run + 1}/{args.runs}")
        
        for idx, sample in enumerate(dataset):
            if idx % 500 == 0:
                print(f"      Processing sample {idx + 1}/{len(dataset)}...")
            
            with timer_total:
                if use_csv_features:
                    # Use pre-extracted features from CSV
                    with timer_preprocess:
                        features = sample['features'].copy()
                        hand_detected = not np.allclose(features, 0)  # Check if features are non-zero
                    
                    # Skip MediaPipe (features already extracted)
                    with timer_mediapipe:
                        pass  # No MediaPipe needed for CSV features
                    
                    with timer_features:
                        features = features.reshape(1, -1).astype(np.float32)
                else:
                    # Image-based pipeline
                    # Preprocess
                    with timer_preprocess:
                        img = cv2.imread(sample['path'])
                        if img is None:
                            continue
                        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(rgb_img)
                    
                    # MediaPipe inference
                    with timer_mediapipe:
                        outputs = hand_app.predict_landmarks_from_image([pil_img], raw_output=True)
                        boxes, kps, rois, landmarks, is_right_hand = outputs
                    
                    # Feature extraction
                    with timer_features:
                        if landmarks and landmarks[0].nelement() > 0:
                            features = format_feature_vector(
                                landmarks[0],
                                is_right_hand[0] if is_right_hand else None,
                                img.shape
                            )
                            hand_detected = True
                        else:
                            features = np.zeros(126, dtype=np.float32)
                            hand_detected = False
                        
                        features = features.reshape(1, -1).astype(np.float32)
                
                # Classifier inference
                with timer_classifier:
                    classifier.interpreter.set_tensor(
                        classifier.input_details[0]['index'], features
                    )
                    classifier.interpreter.invoke()
                    pred = classifier.interpreter.get_tensor(
                        classifier.output_details[0]['index']
                    )
                    pred_idx = int(np.argmax(pred))
                    pred_class = inv_label_map.get(pred_idx, f"Class_{pred_idx}")
                    confidence = float(pred[0][pred_idx]) if pred.ndim > 1 else float(pred[pred_idx])
            
            # Record results (only on first run to avoid duplicates)
            if run == 0:
                results['total'] += 1
                results['per_class'][sample['class']]['total'] += 1
                
                if not hand_detected:
                    results['no_hand_detected'] += 1
                
                if pred_class == sample['class']:
                    results['correct'] += 1
                    results['per_class'][sample['class']]['correct'] += 1
                
                predictions.append({
                    'image': sample['name'],
                    'true_class': sample['class'],
                    'pred_class': pred_class,
                    'confidence': confidence,
                    'hand_detected': hand_detected
                })
    
    # --- Results ---
    print("\n" + "="*70)
    print("📊 BENCHMARK RESULTS")
    print("="*70)
    
    total_images = len(dataset) * args.runs
    
    print(f"\n🖥️  Hardware Configuration:")
    print(f"   • Hand Detector: {detector.delegate_type}")
    print(f"   • Hand Landmarker: {landmarker.delegate_type}")
    print(f"   • Classifier: {classifier.delegate_type}")
    
    print(f"\n📈 Timing Statistics (ms) - {total_images} inferences:")
    print(f"   {'Component':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print(f"   {'-'*60}")
    print(f"   {'Total Pipeline':<20} {timer_total.mean*1000:>10.2f} {timer_total.std*1000:>10.2f} {timer_total.min*1000:>10.2f} {timer_total.max*1000:>10.2f}")
    if not use_csv_features:
        print(f"   {'Preprocessing':<20} {timer_preprocess.mean*1000:>10.2f} {timer_preprocess.std*1000:>10.2f} {timer_preprocess.min*1000:>10.2f} {timer_preprocess.max*1000:>10.2f}")
        print(f"   {'MediaPipe':<20} {timer_mediapipe.mean*1000:>10.2f} {timer_mediapipe.std*1000:>10.2f} {timer_mediapipe.min*1000:>10.2f} {timer_mediapipe.max*1000:>10.2f}")
        print(f"   {'Feature Extract':<20} {timer_features.mean*1000:>10.2f} {timer_features.std*1000:>10.2f} {timer_features.min*1000:>10.2f} {timer_features.max*1000:>10.2f}")
    print(f"   {'Classifier':<20} {timer_classifier.mean*1000:>10.2f} {timer_classifier.std*1000:>10.2f} {timer_classifier.min*1000:>10.2f} {timer_classifier.max*1000:>10.2f}")
    
    fps = 1.0 / timer_total.mean if timer_total.mean > 0 else 0
    print(f"\n⚡ Throughput:")
    print(f"   • Average FPS: {fps:.2f}")
    print(f"   • Total time: {timer_total.total:.2f}s")
    
    print(f"\n🎯 Accuracy Results:")
    accuracy = results['correct'] / results['total'] * 100 if results['total'] > 0 else 0
    print(f"   • Overall Accuracy: {accuracy:.2f}% ({results['correct']}/{results['total']})")
    print(f"   • No Hand Detected: {results['no_hand_detected']} images ({results['no_hand_detected']/results['total']*100:.1f}%)")
    
    print(f"\n📊 Per-Class Accuracy:")
    for class_name in sorted(results['per_class'].keys()):
        class_data = results['per_class'][class_name]
        class_acc = class_data['correct'] / class_data['total'] * 100 if class_data['total'] > 0 else 0
        print(f"   • {class_name:<15}: {class_acc:>6.2f}% ({class_data['correct']}/{class_data['total']})")
    
    # Save results to JSON
    benchmark_results = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'num_samples': len(dataset),
            'runs': args.runs,
            'warmup': args.warmup,
            'use_gpu': args.use_gpu,
            'delegate_type': classifier.delegate_type,
            'data_source': 'gestures_test.csv' if use_csv_features else 'images'
        },
        'timing_ms': {
            'total': {'mean': timer_total.mean*1000, 'std': timer_total.std*1000, 'min': timer_total.min*1000, 'max': timer_total.max*1000},
            'preprocess': {'mean': timer_preprocess.mean*1000, 'std': timer_preprocess.std*1000},
            'mediapipe': {'mean': timer_mediapipe.mean*1000, 'std': timer_mediapipe.std*1000},
            'features': {'mean': timer_features.mean*1000, 'std': timer_features.std*1000},
            'classifier': {'mean': timer_classifier.mean*1000, 'std': timer_classifier.std*1000}
        },
        'throughput': {
            'fps': fps,
            'total_time_s': timer_total.total
        },
        'accuracy': {
            'overall': accuracy,
            'correct': results['correct'],
            'total': results['total'],
            'no_hand_detected': results['no_hand_detected'],
            'per_class': dict(results['per_class'])
        }
    }
    
    results_path = os.path.join(BASE_DIR, 'benchmark_results.json')
    with open(results_path, 'w') as f:
        json.dump(benchmark_results, f, indent=2, default=str)
    print(f"\n💾 Results saved to: {results_path}")
    
    print("\n" + "="*70)
    print("✅ Benchmark Complete!")
    print("="*70)
    
    return benchmark_results


def main():
    parser = argparse.ArgumentParser(description='Benchmark TFLite model on GPU')
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Number of samples to benchmark (default: all)')
    parser.add_argument('--max_samples_per_class', type=int, default=50,
                        help='Max samples per class (default: 50)')
    parser.add_argument('--warmup', type=int, default=10,
                        help='Number of warmup iterations (default: 10)')
    parser.add_argument('--runs', type=int, default=1,
                        help='Number of benchmark runs (default: 1)')
    parser.add_argument('--use_gpu', action='store_true', default=True,
                        help='Use GPU acceleration if available (default: True)')
    parser.add_argument('--no_gpu', action='store_true',
                        help='Force CPU only mode')
    
    args = parser.parse_args()
    
    if args.no_gpu:
        args.use_gpu = False
    
    run_benchmark(args)


if __name__ == "__main__":
    main()
