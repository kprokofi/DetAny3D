#!/usr/bin/env python3
"""
DetAny3D Device Benchmark Tool
Supports: CUDA, CPU, Intel XPU (Arc GPU via upstream PyTorch)

Measures:
- Inference latency (mean, std, P50, P95, P99)
- Throughput (FPS)
- Model parameters and memory usage
- Optional FLOPS counting

Requirements for Intel XPU:
    PyTorch 2.4+ with XPU support (upstream)
    Intel GPU drivers installed
    See: https://pytorch.org/docs/stable/notes/get_start_xpu.html

Usage:
    # CUDA benchmark
    python benchmark_detany3d.py --device cuda

    # CPU benchmark (reduced iterations)
    python benchmark_detany3d.py --device cpu --batch-sizes 1 2 --num-iterations 50

    # Intel XPU benchmark (requires PyTorch 2.4+ with XPU support)
    python benchmark_detany3d.py --device xpu
"""

import os
import sys
import argparse
import logging
import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image

# Setup paths
sys.dont_write_bytecode = True
sys.path.append(os.getcwd())
sys.path.append('/home/kprokofi/3d_object_detection/DetAny3D')

# DetAny3D imports
try:
    from train_utils import *
    from wrap_model import WrapModel
    import yaml
    from box import Box
    DETANY3D_AVAILABLE = True
except ImportError as e:
    logging.error(f"DetAny3D imports failed: {e}")
    DETANY3D_AVAILABLE = False
    sys.exit(1)

# Try to import SAM transform
try:
    from segment_anything.utils.transforms import ResizeLongestSide
    SAM_AVAILABLE = True
except ImportError:
    try:
        from transformers import SamProcessor
        SAM_AVAILABLE = False
        logging.warning("Using alternative SAM processor")
    except ImportError:
        logging.error("SAM transforms not available")
        sys.exit(1)

# Try to import fvcore for FLOPS counting
try:
    from fvcore.nn import FlopCountAnalysis
    FVCORE_AVAILABLE = True
except ImportError:
    FVCORE_AVAILABLE = False
    logging.warning("fvcore not available. FLOPS counting disabled. Install: pip install fvcore")

# Check for Intel XPU support (upstream PyTorch 2.4+)
XPU_AVAILABLE = hasattr(torch, 'xpu') and torch.xpu.is_available()
if XPU_AVAILABLE:
    logging.info(f"Intel XPU detected: {torch.xpu.device_count()} device(s) available")
    logging.info(f"XPU Device 0: {torch.xpu.get_device_name(0)}")
else:
    logging.info("Intel XPU not available. For XPU support, install PyTorch 2.4+ with XPU")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DetAny3DBenchmark:
    """Benchmark DetAny3D model across different devices"""
    
    def __init__(self, config_path: str, weights_path: str, device: str = 'cuda'):
        """
        Initialize benchmark
        
        Args:
            config_path: Path to model config file
            weights_path: Path to model weights
            device: Device to use ('cuda', 'cpu', 'xpu', 'cuda:0', etc.)
        """
        self.device = self._setup_device(device)
        self.device_type = device.split(':')[0]
        
        logger.info(f"Initializing DetAny3D on device: {self.device}")
        
        # Load configuration
        self.cfg = self._load_config(config_path)
        
        # Build and load model
        self.model = self._load_model(weights_path)
        
        # Setup SAM transforms
        self.sam_trans = ResizeLongestSide(self.cfg.model.pad) if SAM_AVAILABLE else None
        
        # Count parameters
        self.model_params = self._count_parameters()
        
        logger.info(f"Model loaded successfully on {self.device}")
        logger.info(f"Parameters: {self.model_params['total']:.2f}M ({self.model_params['trainable']:.2f}M trainable)")
        logger.info(f"Model size: {self.model_params['total_mb']:.1f} MB")
    
    def _setup_device(self, device: str) -> str:
        """Setup and validate device"""
        device_lower = device.lower()
        
        if device_lower.startswith('cuda'):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available")
            if ':' in device_lower:
                gpu_id = int(device_lower.split(':')[1])
                torch.cuda.set_device(gpu_id)
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
            return device_lower
            
        elif device_lower == 'cpu':
            logger.info("Using CPU device")
            return 'cpu'
            
        elif device_lower == 'xpu':
            if not XPU_AVAILABLE:
                raise RuntimeError(
                    "XPU requested but not available. "
                    "Ensure you have:\n"
                    "  1. PyTorch 2.4+ with XPU support installed\n"
                    "  2. Intel GPU drivers installed\n"
                    "  See: https://pytorch.org/docs/stable/notes/get_start_xpu.html"
                )
            
            if ':' in device:
                xpu_id = int(device.split(':')[1])
                logger.info(f"Using XPU device {xpu_id}: {torch.xpu.get_device_name(xpu_id)}")
                return f'xpu:{xpu_id}'
            else:
                logger.info(f"Using XPU device 0: {torch.xpu.get_device_name(0)}")
                return 'xpu'
        else:
            raise ValueError(f"Unknown device: {device}. Use 'cuda', 'cpu', or 'xpu'")
    
    def _load_config(self, config_path: str):
        """Load configuration file"""
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg_dict = yaml.load(f.read(), Loader=yaml.FullLoader)
        return Box(cfg_dict)
    
    def _load_model(self, weights_path: str):
        """Load and prepare model"""
        # Disable distributed training
        torch.distributed.is_available = lambda: False
        torch.distributed.is_initialized = lambda: False
        torch.distributed.get_world_size = lambda group=None: 1
        torch.distributed.get_rank = lambda group=None: 0
        
        # Build model
        model = WrapModel(self.cfg)
        
        # Load weights
        checkpoint = torch.load(weights_path, map_location=self.device)
        new_model_dict = model.state_dict()
        
        for k, v in new_model_dict.items():
            if k in checkpoint['state_dict'].keys() and checkpoint['state_dict'][k].size() == new_model_dict[k].size():
                new_model_dict[k] = checkpoint['state_dict'][k].detach()
        
        model.load_state_dict(new_model_dict)
        model.to(self.device)
        model.setup()
        model.eval()
        
        return model
    
    def _count_parameters(self) -> Dict:
        """Count model parameters and size"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        # Calculate model size
        param_size = sum(p.nelement() * p.element_size() for p in self.model.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in self.model.buffers())
        size_mb = (param_size + buffer_size) / 1024**2
        
        return {
            'total': total_params / 1e6,
            'trainable': trainable_params / 1e6,
            'total_mb': size_mb,
            'total_gb': size_mb / 1024
        }
    
    def generate_random_images(self, batch_size: int, image_size: Tuple[int, int]) -> List[np.ndarray]:
        """Generate random synthetic images"""
        width, height = image_size
        images = []
        for _ in range(batch_size):
            img = np.random.randint(0, 256, size=(height, width, 3), dtype=np.uint8)
            images.append(img)
        return images
    
    def _crop_hw(self, img):
        """Center crop image to be divisible by 14"""
        if img.dim() == 4:
            img = img.squeeze(0)
        h, w = img.shape[1:3]
        
        new_h = (h // 14) * 14
        new_w = (w // 14) * 14
        
        center_h, center_w = h // 2, w // 2
        start_h = center_h - new_h // 2
        start_w = center_w - new_w // 2
        
        img_cropped = img[:, start_h:start_h + new_h, start_w:start_w + new_w]
        return img_cropped.unsqueeze(0)
    
    def _preprocess_for_sam(self, x, cfg):
        """Preprocess for SAM"""
        sam_pixel_mean = torch.Tensor(cfg.dataset.pixel_mean).view(-1, 1, 1)
        sam_pixel_std = torch.Tensor(cfg.dataset.pixel_std).view(-1, 1, 1)
        x = (x - sam_pixel_mean) / sam_pixel_std
        
        h, w = x.shape[-2:]
        padh = cfg.model.pad - h
        padw = cfg.model.pad - w
        x = F.pad(x, (0, padw, 0, padh))
        return x
    
    def _preprocess_for_dino(self, x):
        """Preprocess for GroundingDINO"""
        x = x / 255
        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
        IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x
    
    def preprocess_images(self, images: List[np.ndarray]) -> List[Dict]:
        """Preprocess images for inference"""
        batch_inputs = []
        
        for img in images:
            # Convert to tensor
            original_size = tuple(img.shape[:-1])
            img_tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)
            
            # Apply SAM transform
            if self.sam_trans:
                img_tensor = self.sam_trans.apply_image_torch(img_tensor)
            
            # Crop
            img_tensor = self._crop_hw(img_tensor)
            before_pad_size = tuple(img_tensor.shape[2:])
            
            # Preprocess for SAM and DINO
            img_for_sam = self._preprocess_for_sam(img_tensor, self.cfg).to(self.device)
            img_for_dino = self._preprocess_for_dino(img_tensor).to(self.device)
            
            # Calculate vit_pad_size
            if self.cfg.model.vit_pad_mask:
                vit_pad_size = (before_pad_size[0] // self.cfg.model.image_encoder.patch_size,
                               before_pad_size[1] // self.cfg.model.image_encoder.patch_size)
            else:
                vit_pad_size = (self.cfg.model.pad // self.cfg.model.image_encoder.patch_size,
                               self.cfg.model.pad // self.cfg.model.image_encoder.patch_size)
            
            # Create dummy bounding box (for benchmarking)
            bbox_2d = torch.tensor([[100, 100, 300, 300]], dtype=torch.int)
            if self.sam_trans:
                bbox_2d = self.sam_trans.apply_boxes_torch(bbox_2d, original_size)
            bbox_2d = bbox_2d.to(self.device)
            
            input_dict = {
                "images": img_for_sam,
                'vit_pad_size': torch.tensor(vit_pad_size).to(self.device).unsqueeze(0),
                "images_shape": torch.Tensor(before_pad_size).to(self.device).unsqueeze(0),
                "image_for_dino": img_for_dino,
                "boxes_coords": bbox_2d,
            }
            
            batch_inputs.append(input_dict)
        
        return batch_inputs
    
    def synchronize(self):
        """Synchronize device for accurate timing"""
        if self.device_type == 'cuda':
            torch.cuda.synchronize()
        elif self.device_type == 'xpu' and hasattr(torch, 'xpu'):
            torch.xpu.synchronize()
        # CPU doesn't need synchronization
    
    def benchmark(self, batch_sizes: List[int] = [1, 2, 4],
                  num_iterations: int = 100, warmup_iterations: int = 10,
                  image_size: Tuple[int, int] = (1242, 375),
                  compute_flops: bool = True) -> Dict:
        """
        Run comprehensive benchmark
        
        Args:
            batch_sizes: List of batch sizes to test
            num_iterations: Number of iterations per batch size
            warmup_iterations: Number of warmup iterations
            image_size: (width, height) of generated images
            compute_flops: Whether to compute FLOPS
            
        Returns:
            Dictionary with benchmark results
        """
        logger.info("="*60)
        logger.info(f"BENCHMARK CONFIGURATION")
        logger.info("="*60)
        logger.info(f"Device: {self.device}")
        logger.info(f"Image size: {image_size}")
        logger.info(f"Batch sizes: {batch_sizes}")
        logger.info(f"Iterations: {num_iterations} (warmup: {warmup_iterations})")
        logger.info("="*60)
        
        results = {
            'device': self.device,
            'device_type': self.device_type,
            'image_size': image_size,
            'num_iterations': num_iterations,
            'warmup_iterations': warmup_iterations,
            'model_params': self.model_params,
            'batch_results': {}
        }
        
        # Compute FLOPS if requested
        if compute_flops and FVCORE_AVAILABLE:
            try:
                logger.info("\nComputing FLOPS...")
                flops_result = self._compute_flops(image_size)
                results['flops'] = flops_result
                logger.info(f"FLOPS: {flops_result['gflops']:.2f} GFLOPs ({flops_result['gmacs']:.2f} GMACs)")
            except Exception as e:
                logger.warning(f"FLOPS computation failed: {e}")
                results['flops'] = None
        else:
            results['flops'] = None
        
        # Benchmark each batch size
        for batch_size in batch_sizes:
            logger.info(f"\n{'='*60}")
            logger.info(f"BENCHMARKING BATCH SIZE: {batch_size}")
            logger.info(f"{'='*60}")
            
            batch_result = self._benchmark_batch_size(
                batch_size, num_iterations, warmup_iterations, image_size
            )
            
            results['batch_results'][batch_size] = batch_result
            
            # Print summary
            self._print_batch_summary(batch_size, batch_result)
        
        return results
    
    def _compute_flops(self, image_size: Tuple[int, int]) -> Dict:
        """Compute FLOPS for the model"""
        width, height = image_size
        
        # Generate sample image
        img = np.random.randint(0, 256, size=(height, width, 3), dtype=np.uint8)
        
        # Preprocess
        sample_input = self.preprocess_images([img])[0]
        
        # Compute FLOPS
        flop_counter = FlopCountAnalysis(self.model, (sample_input,))
        flops_total = flop_counter.total()
        
        return {
            'total_flops': int(flops_total),
            'gflops': flops_total / 1e9,
            'gmacs': flops_total / 2 / 1e9
        }
    
    def _benchmark_batch_size(self, batch_size: int, num_iterations: int,
                              warmup_iterations: int, image_size: Tuple[int, int]) -> Dict:
        """Benchmark a specific batch size"""
        
        # Generate random images
        logger.info(f"Generating {batch_size} random images...")
        images = self.generate_random_images(batch_size, image_size)
        
        # Preprocess
        logger.info("Preprocessing images...")
        batch_inputs = self.preprocess_images(images)
        
        # Warmup
        logger.info(f"Running {warmup_iterations} warmup iterations...")
        for _ in range(warmup_iterations):
            with torch.no_grad():
                for input_dict in batch_inputs:
                    _ = self.model(input_dict)
            self.synchronize()
        
        # Benchmark
        logger.info(f"Running {num_iterations} benchmark iterations...")
        latencies = []
        
        for _ in tqdm(range(num_iterations), desc=f"Batch {batch_size}"):
            self.synchronize()
            start = time.time()
            
            with torch.no_grad():
                for input_dict in batch_inputs:
                    outputs = self.model(input_dict)
            
            self.synchronize()
            end = time.time()
            
            latencies.append(end - start)
        
        # Compute statistics
        latencies_ms = np.array(latencies) * 1000
        
        result = {
            'batch_size': batch_size,
            'latency_mean_ms': float(np.mean(latencies_ms)),
            'latency_std_ms': float(np.std(latencies_ms)),
            'latency_min_ms': float(np.min(latencies_ms)),
            'latency_max_ms': float(np.max(latencies_ms)),
            'latency_p50_ms': float(np.percentile(latencies_ms, 50)),
            'latency_p95_ms': float(np.percentile(latencies_ms, 95)),
            'latency_p99_ms': float(np.percentile(latencies_ms, 99)),
            'throughput_fps': batch_size / np.mean(latencies),
            'per_image_latency_ms': float(np.mean(latencies_ms) / batch_size),
            'per_image_fps': batch_size / np.mean(latencies_ms) * 1000
        }
        
        # Memory usage
        if self.device_type == 'cuda':
            result['memory_allocated_mb'] = torch.cuda.memory_allocated() / 1024**2
            result['memory_reserved_mb'] = torch.cuda.memory_reserved() / 1024**2
        elif self.device_type == 'xpu' and hasattr(torch, 'xpu'):
            try:
                result['memory_allocated_mb'] = torch.xpu.memory_allocated() / 1024**2
                result['memory_reserved_mb'] = torch.xpu.memory_reserved() / 1024**2
            except:
                pass
        
        return result
    
    def _print_batch_summary(self, batch_size: int, result: Dict):
        """Print summary for a batch size"""
        logger.info(f"\nBatch {batch_size} Results:")
        logger.info(f"  Latency (mean ± std): {result['latency_mean_ms']:.2f} ± {result['latency_std_ms']:.2f} ms")
        logger.info(f"  Latency (min/max): {result['latency_min_ms']:.2f} / {result['latency_max_ms']:.2f} ms")
        logger.info(f"  Latency (P50/P95/P99): {result['latency_p50_ms']:.2f} / {result['latency_p95_ms']:.2f} / {result['latency_p99_ms']:.2f} ms")
        logger.info(f"  Throughput: {result['throughput_fps']:.2f} FPS")
        logger.info(f"  Per-image: {result['per_image_latency_ms']:.2f} ms ({result['per_image_fps']:.2f} FPS)")
        
        if 'memory_allocated_mb' in result:
            logger.info(f"  Memory: {result['memory_allocated_mb']:.1f} MB allocated, {result['memory_reserved_mb']:.1f} MB reserved")
    
    def print_final_summary(self, results: Dict):
        """Print comprehensive final summary"""
        print("\n" + "="*70)
        print(f"DetAny3D Benchmark Results - {results['device_type'].upper()}")
        print("="*70)
        print(f"\nDevice: {results['device']}")
        print(f"Image Size: {results['image_size']}")
        print(f"Iterations: {results['num_iterations']} (warmup: {results['warmup_iterations']})")
        print(f"Model Parameters: {results['model_params']['total']:.2f}M")
        print(f"Model Size: {results['model_params']['total_mb']:.1f} MB")
        
        if results['flops']:
            print(f"FLOPS: {results['flops']['gflops']:.2f} GFLOPs ({results['flops']['gmacs']:.2f} GMACs)")
        
        print("\n" + "-"*70)
        print(f"{'Batch':<8} {'Latency (ms)':<20} {'Throughput':<15} {'Per-Image (ms)':<15}")
        print("-"*70)
        
        for batch_size, result in sorted(results['batch_results'].items()):
            latency_str = f"{result['latency_mean_ms']:.2f} ± {result['latency_std_ms']:.2f}"
            throughput_str = f"{result['throughput_fps']:.2f} FPS"
            per_image_str = f"{result['per_image_latency_ms']:.2f}"
            
            print(f"{batch_size:<8} {latency_str:<20} {throughput_str:<15} {per_image_str:<15}")
        
        print("-"*70)
        
        # Print detailed statistics for batch_size=1
        if 1 in results['batch_results']:
            print("\nDetailed Statistics (Batch Size = 1):")
            print("-"*70)
            r = results['batch_results'][1]
            print(f"  Latency Min:  {r['latency_min_ms']:.2f} ms")
            print(f"  Latency P50:  {r['latency_p50_ms']:.2f} ms")
            print(f"  Latency P95:  {r['latency_p95_ms']:.2f} ms")
            print(f"  Latency P99:  {r['latency_p99_ms']:.2f} ms")
            print(f"  Latency Max:  {r['latency_max_ms']:.2f} ms")
            print(f"  FPS:          {r['per_image_fps']:.2f}")
            
            if 'memory_allocated_mb' in r:
                print(f"  Memory:       {r['memory_allocated_mb']:.1f} MB allocated")
        
        # Print key takeaways
        print("\n" + "="*70)
        print("KEY TAKEAWAYS")
        print("="*70)
        
        best_throughput = max(results['batch_results'].items(), 
                             key=lambda x: x[1]['throughput_fps'])
        best_per_image = min(results['batch_results'].items(),
                            key=lambda x: x[1]['per_image_latency_ms'])
        
        print(f"  • Best throughput: {best_throughput[1]['throughput_fps']:.2f} FPS (batch_size={best_throughput[0]})")
        print(f"  • Fastest per-image: {best_per_image[1]['per_image_latency_ms']:.2f} ms (batch_size={best_per_image[0]})")
        print(f"  • Model complexity: {results['model_params']['total']:.1f}M parameters")
        if results['flops']:
            print(f"  • Computational cost: {results['flops']['gflops']:.1f} GFLOPs")
        
        print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark DetAny3D on different devices (CUDA, CPU, XPU)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # CUDA benchmark
  python benchmark_detany3d.py --device cuda

  # CPU benchmark with reduced iterations
  python benchmark_detany3d.py --device cpu --batch-sizes 1 2 --num-iterations 50

  # Intel XPU (Arc GPU) benchmark
  python benchmark_detany3d.py --device xpu
        """
    )
    
    parser.add_argument('--config', 
                       default='/home/kprokofi/3d_object_detection/DetAny3D/detect_anything/configs/demo.yaml',
                       help='Path to model config file')
    parser.add_argument('--weights',
                       default='/home/kprokofi/3d_object_detection/DetAny3D/checkpoints/detany3d_ckpts/zero_shot_category_ckpt.pth',
                       help='Path to model weights')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu', 'xpu', 'cuda:0', 'cuda:1'],
                       help='Device to benchmark (default: cuda)')
    
    # Benchmark parameters
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[1],
                       help='Batch sizes to test (default: 1 2 4)')
    parser.add_argument('--num-iterations', type=int, default=100,
                       help='Number of iterations per batch size (default: 100)')
    parser.add_argument('--warmup-iterations', type=int, default=10,
                       help='Number of warmup iterations (default: 10)')
    parser.add_argument('--image-width', type=int, default=1242,
                       help='Width of generated images (default: 1242)')
    parser.add_argument('--image-height', type=int, default=375,
                       help='Height of generated images (default: 375)')
    parser.add_argument('--no-flops', action='store_true',
                       help='Disable FLOPS counting')
    
    args = parser.parse_args()
    
    # Initialize benchmark
    benchmark = DetAny3DBenchmark(
        config_path=args.config,
        weights_path=args.weights,
        device=args.device
    )
    
    # Run benchmark
    results = benchmark.benchmark(
        batch_sizes=args.batch_sizes,
        num_iterations=args.num_iterations,
        warmup_iterations=args.warmup_iterations,
        image_size=(args.image_width, args.image_height),
        compute_flops=not args.no_flops
    )
    
    # Print final summary
    benchmark.print_final_summary(results)
    
    logger.info("\n" + "="*60)
    logger.info("BENCHMARK COMPLETED SUCCESSFULLY")
    logger.info("="*60)


if __name__ == '__main__':
    main()
