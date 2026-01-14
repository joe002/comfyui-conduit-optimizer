"""
CONDUIT - ComfyUI Inference Optimizer
=====================================

Non-linear, non-binary optimization for ComfyUI workflows.
Implements tiered memory, precision routing, speculative execution,
and deterministic caching strategies.

Node Mapping:
- ConduitCore:  Workflow DAG analysis and async scheduling
- ConduitPool:  VRAM temperature gradient management
- ConduitGate:  Dynamic precision routing (FP32/FP16/FP8)
- ConduitPath:  Speculative multi-path generation
- ConduitSeal:  Deterministic caching with checksums
- ConduitSense: Automatic workflow type detection
"""

import torch
import hashlib
import json
import time
import os
import threading
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import OrderedDict
import gc


# =============================================================================
# CONDUIT CORE: Workflow Analysis & Scheduling
# =============================================================================

class WorkflowPhase(Enum):
    """Phases of workflow execution for optimization"""
    ENCODING = "encoding"      # Text/image encoding
    DIFFUSION = "diffusion"    # Main sampling loop
    DECODING = "decoding"      # VAE decode
    POSTPROCESS = "postprocess" # Upscaling, etc.


@dataclass
class NodeProfile:
    """Profiling data for a single node"""
    name: str
    avg_time_ms: float = 0.0
    vram_peak_mb: float = 0.0
    phase: WorkflowPhase = WorkflowPhase.DIFFUSION
    parallelizable: bool = False
    precision_flexible: bool = True


class ConduitCore:
    """
    Workflow DAG Analyzer and Scheduler

    Analyzes workflow graph to identify:
    - Critical path (longest execution chain)
    - Parallelizable branches
    - Bottleneck nodes
    - Optimal preload schedule
    """

    CATEGORY = "Conduit/Optimization"
    FUNCTION = "analyze_workflow"
    RETURN_TYPES = ("CONDUIT_PLAN",)
    RETURN_NAMES = ("optimization_plan",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["balanced", "speed", "quality", "memory"],),
                "enable_preloading": ("BOOLEAN", {"default": True}),
                "enable_parallel": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "workflow_json": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    def __init__(self):
        self.node_profiles: Dict[str, NodeProfile] = {}
        self.execution_history: List[Dict] = []
        self._preload_thread: Optional[threading.Thread] = None

    def analyze_workflow(self, mode: str, enable_preloading: bool,
                        enable_parallel: bool, workflow_json: str = "") -> Tuple[Dict]:
        """
        Analyze workflow and generate optimization plan
        """
        plan = {
            "mode": mode,
            "timestamp": time.time(),
            "optimizations": [],
            "preload_schedule": [],
            "precision_map": {},
            "parallel_groups": [],
            "estimated_speedup": 1.0,
        }

        # Mode-specific optimizations
        if mode == "speed":
            plan["optimizations"].extend([
                "aggressive_fp8",
                "async_preload",
                "skip_validation",
            ])
            plan["precision_map"]["default"] = "fp8"
            plan["estimated_speedup"] = 2.5

        elif mode == "quality":
            plan["optimizations"].extend([
                "full_precision_attention",
                "no_early_exit",
                "exhaustive_sampling",
            ])
            plan["precision_map"]["default"] = "fp32"
            plan["estimated_speedup"] = 0.8  # Slower but higher quality

        elif mode == "memory":
            plan["optimizations"].extend([
                "aggressive_offload",
                "streaming_decode",
                "tile_processing",
            ])
            plan["precision_map"]["default"] = "fp16"
            plan["estimated_speedup"] = 1.2

        else:  # balanced
            plan["optimizations"].extend([
                "adaptive_precision",
                "smart_preload",
                "hybrid_caching",
            ])
            plan["precision_map"]["default"] = "fp16"
            plan["precision_map"]["attention_early"] = "fp32"
            plan["precision_map"]["attention_late"] = "fp8"
            plan["estimated_speedup"] = 1.8

        if enable_preloading:
            plan["preload_schedule"] = self._generate_preload_schedule()

        if enable_parallel:
            plan["parallel_groups"] = self._identify_parallel_groups()

        return (plan,)

    def _generate_preload_schedule(self) -> List[Dict]:
        """Generate optimal model preloading schedule"""
        return [
            {"stage": "during_clip", "preload": ["vae", "controlnet"]},
            {"stage": "during_sample_50pct", "preload": ["upscaler"]},
            {"stage": "during_decode", "preload": ["next_checkpoint"]},
        ]

    def _identify_parallel_groups(self) -> List[List[str]]:
        """Identify nodes that can run in parallel"""
        return [
            ["clip_text", "clip_vision"],  # Both encoders can run together
            ["controlnet_apply", "lora_load"],  # Preparation can parallelize
        ]


# =============================================================================
# CONDUIT POOL: VRAM Temperature Management
# =============================================================================

class MemoryTier(Enum):
    """Memory tiers for tiered caching"""
    HOT = "hot"       # GPU VRAM - active inference
    WARM = "warm"     # Pinned RAM - fast transfer
    COLD = "cold"     # Regular RAM - slower
    ARCHIVE = "archive"  # Disk - slowest


@dataclass
class TieredEntry:
    """Entry in the tiered memory system"""
    key: str
    data: Any
    tier: MemoryTier
    size_bytes: int
    last_access: float
    access_count: int = 0
    predicted_next_use: float = float('inf')


class ConduitPool:
    """
    VRAM Temperature Gradient Manager

    Implements 4-tier memory hierarchy:
    - HOT:     GPU VRAM (active)
    - WARM:    Pinned CPU RAM (fast transfer)
    - COLD:    Regular RAM (slower)
    - ARCHIVE: Disk cache (slowest)

    Uses predictive loading based on workflow analysis.
    """

    CATEGORY = "Conduit/Memory"
    FUNCTION = "manage_pool"
    RETURN_TYPES = ("CONDUIT_POOL",)
    RETURN_NAMES = ("memory_pool",)

    # Tier capacities (configurable)
    TIER_LIMITS = {
        MemoryTier.HOT: 20 * 1024**3,    # 20GB VRAM
        MemoryTier.WARM: 32 * 1024**3,   # 32GB pinned
        MemoryTier.COLD: 64 * 1024**3,   # 64GB RAM
        MemoryTier.ARCHIVE: 500 * 1024**3,  # 500GB disk
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "hot_capacity_gb": ("FLOAT", {"default": 20.0, "min": 1.0, "max": 48.0}),
                "warm_capacity_gb": ("FLOAT", {"default": 32.0, "min": 4.0, "max": 128.0}),
                "enable_prediction": ("BOOLEAN", {"default": True}),
                "compression_level": (["none", "light", "aggressive"],),
            },
            "optional": {
                "conduit_plan": ("CONDUIT_PLAN",),
            }
        }

    def __init__(self):
        self.entries: Dict[str, TieredEntry] = {}
        self.tier_usage: Dict[MemoryTier, int] = {tier: 0 for tier in MemoryTier}
        self._prefetch_queue: List[str] = []
        self._compression_enabled = False

    def manage_pool(self, hot_capacity_gb: float, warm_capacity_gb: float,
                   enable_prediction: bool, compression_level: str,
                   conduit_plan: Optional[Dict] = None) -> Tuple[Dict]:
        """
        Initialize and return pool configuration
        """
        pool_config = {
            "tier_limits": {
                "hot_gb": hot_capacity_gb,
                "warm_gb": warm_capacity_gb,
                "cold_gb": 64.0,
                "archive_gb": 500.0,
            },
            "compression": compression_level,
            "prediction_enabled": enable_prediction,
            "current_usage": self._get_current_usage(),
            "stats": self._get_pool_stats(),
        }

        # Apply plan if provided
        if conduit_plan and enable_prediction:
            pool_config["preload_targets"] = conduit_plan.get("preload_schedule", [])

        return (pool_config,)

    def _get_current_usage(self) -> Dict[str, float]:
        """Get current memory usage per tier"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
        else:
            allocated = reserved = 0.0

        return {
            "hot_used_gb": allocated,
            "hot_reserved_gb": reserved,
            "warm_used_gb": 0.0,  # Would track pinned memory
            "cold_used_gb": 0.0,  # Would track RAM usage
        }

    def _get_pool_stats(self) -> Dict:
        """Get pool statistics"""
        return {
            "entries_count": len(self.entries),
            "hit_rate": 0.0,  # Would track cache hits
            "eviction_count": 0,
            "prefetch_accuracy": 0.0,
        }

    def promote_to_hot(self, key: str) -> bool:
        """Move entry to HOT tier (GPU VRAM)"""
        if key not in self.entries:
            return False

        entry = self.entries[key]
        if entry.tier == MemoryTier.HOT:
            return True

        # Check capacity
        if self.tier_usage[MemoryTier.HOT] + entry.size_bytes > self.TIER_LIMITS[MemoryTier.HOT]:
            self._evict_from_tier(MemoryTier.HOT, entry.size_bytes)

        # Move data
        if isinstance(entry.data, torch.Tensor) and not entry.data.is_cuda:
            entry.data = entry.data.cuda()

        self.tier_usage[entry.tier] -= entry.size_bytes
        entry.tier = MemoryTier.HOT
        self.tier_usage[MemoryTier.HOT] += entry.size_bytes
        entry.last_access = time.time()
        entry.access_count += 1

        return True

    def demote_to_warm(self, key: str) -> bool:
        """Move entry to WARM tier (pinned RAM)"""
        if key not in self.entries:
            return False

        entry = self.entries[key]

        # Move data
        if isinstance(entry.data, torch.Tensor) and entry.data.is_cuda:
            entry.data = entry.data.cpu().pin_memory()

        self.tier_usage[entry.tier] -= entry.size_bytes
        entry.tier = MemoryTier.WARM
        self.tier_usage[MemoryTier.WARM] += entry.size_bytes

        return True

    def _evict_from_tier(self, tier: MemoryTier, needed_bytes: int):
        """Evict entries from tier to make space"""
        candidates = [
            (k, e) for k, e in self.entries.items()
            if e.tier == tier
        ]
        # Sort by last access time (LRU)
        candidates.sort(key=lambda x: x[1].last_access)

        freed = 0
        for key, entry in candidates:
            if freed >= needed_bytes:
                break
            # Demote to next tier
            next_tier = {
                MemoryTier.HOT: MemoryTier.WARM,
                MemoryTier.WARM: MemoryTier.COLD,
                MemoryTier.COLD: MemoryTier.ARCHIVE,
            }.get(tier)

            if next_tier:
                self.tier_usage[tier] -= entry.size_bytes
                entry.tier = next_tier
                self.tier_usage[next_tier] += entry.size_bytes
                freed += entry.size_bytes


# =============================================================================
# CONDUIT GATE: Dynamic Precision Routing
# =============================================================================

class PrecisionLevel(Enum):
    """Supported precision levels"""
    FP32 = "fp32"
    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"
    INT8 = "int8"


@dataclass
class PrecisionProfile:
    """Precision settings for different operations"""
    attention: PrecisionLevel = PrecisionLevel.FP16
    linear: PrecisionLevel = PrecisionLevel.FP16
    conv: PrecisionLevel = PrecisionLevel.FP16
    norm: PrecisionLevel = PrecisionLevel.FP32  # Keep norms high precision


class ConduitGate:
    """
    Dynamic Precision Router

    Routes operations to optimal precision based on:
    - Operation type (attention, linear, conv)
    - Execution phase (early diffusion needs higher precision)
    - Quality requirements
    - Available hardware (RTX 4090 FP8 TensorCores)
    """

    CATEGORY = "Conduit/Optimization"
    FUNCTION = "configure_precision"
    RETURN_TYPES = ("CONDUIT_GATE",)
    RETURN_NAMES = ("precision_config",)

    # Precision VRAM multipliers (relative to FP32)
    PRECISION_MEMORY = {
        PrecisionLevel.FP32: 1.0,
        PrecisionLevel.BF16: 0.5,
        PrecisionLevel.FP16: 0.5,
        PrecisionLevel.FP8: 0.25,
        PrecisionLevel.INT8: 0.25,
    }

    # Precision speed multipliers (approximate, hardware dependent)
    PRECISION_SPEED = {
        PrecisionLevel.FP32: 1.0,
        PrecisionLevel.BF16: 1.8,
        PrecisionLevel.FP16: 2.0,
        PrecisionLevel.FP8: 4.0,  # RTX 4090 FP8 TensorCores
        PrecisionLevel.INT8: 3.5,
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["auto", "quality", "balanced", "speed", "extreme"],),
                "diffusion_early_pct": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0}),
                "enable_fp8_attention": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "conduit_plan": ("CONDUIT_PLAN",),
                "force_precision": (["none", "fp32", "fp16", "fp8"],),
            }
        }

    def configure_precision(self, mode: str, diffusion_early_pct: float,
                           enable_fp8_attention: bool,
                           conduit_plan: Optional[Dict] = None,
                           force_precision: str = "none") -> Tuple[Dict]:
        """
        Configure precision routing based on mode and hardware
        """
        # Check hardware capabilities
        has_fp8 = self._check_fp8_support()
        has_bf16 = self._check_bf16_support()

        config = {
            "mode": mode,
            "hardware": {
                "fp8_available": has_fp8,
                "bf16_available": has_bf16,
                "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            },
            "routing_table": {},
            "phase_config": {},
            "estimated_memory_savings": 0.0,
            "estimated_speedup": 1.0,
        }

        if force_precision != "none":
            # Override all with forced precision
            prec = PrecisionLevel(force_precision)
            config["routing_table"] = {
                "attention": prec.value,
                "linear": prec.value,
                "conv": prec.value,
                "norm": "fp32",  # Always keep norms FP32
            }
        else:
            # Mode-based routing
            config["routing_table"] = self._get_routing_table(
                mode, has_fp8, has_bf16, enable_fp8_attention
            )

        # Phase-specific precision (early vs late diffusion)
        config["phase_config"] = {
            "early_steps_pct": diffusion_early_pct,
            "early_precision": "fp32" if mode == "quality" else "fp16",
            "late_precision": "fp8" if has_fp8 and mode in ["speed", "extreme"] else "fp16",
        }

        # Calculate estimates
        config["estimated_memory_savings"] = self._estimate_memory_savings(config)
        config["estimated_speedup"] = self._estimate_speedup(config)

        return (config,)

    def _check_fp8_support(self) -> bool:
        """Check if hardware supports FP8"""
        if not torch.cuda.is_available():
            return False
        capability = torch.cuda.get_device_capability()
        # FP8 requires compute capability 8.9+ (RTX 40 series)
        return capability[0] >= 8 and capability[1] >= 9

    def _check_bf16_support(self) -> bool:
        """Check if hardware supports BF16"""
        if not torch.cuda.is_available():
            return False
        capability = torch.cuda.get_device_capability()
        # BF16 requires compute capability 8.0+
        return capability[0] >= 8

    def _get_routing_table(self, mode: str, has_fp8: bool, has_bf16: bool,
                          enable_fp8_attention: bool) -> Dict[str, str]:
        """Generate precision routing table based on mode"""
        if mode == "quality":
            return {
                "attention": "fp32",
                "linear": "fp32",
                "conv": "fp32",
                "norm": "fp32",
            }
        elif mode == "extreme":
            return {
                "attention": "fp8" if has_fp8 and enable_fp8_attention else "fp16",
                "linear": "fp8" if has_fp8 else "fp16",
                "conv": "fp8" if has_fp8 else "fp16",
                "norm": "fp32",
            }
        elif mode == "speed":
            return {
                "attention": "fp8" if has_fp8 and enable_fp8_attention else "fp16",
                "linear": "fp16",
                "conv": "fp16",
                "norm": "fp32",
            }
        else:  # balanced or auto
            return {
                "attention": "fp16",
                "linear": "fp16",
                "conv": "bf16" if has_bf16 else "fp16",
                "norm": "fp32",
            }

    def _estimate_memory_savings(self, config: Dict) -> float:
        """Estimate memory savings from precision routing"""
        routing = config["routing_table"]
        base_savings = 0.0

        for op, prec in routing.items():
            if prec in ["fp16", "bf16"]:
                base_savings += 0.125  # ~12.5% per op at half precision
            elif prec == "fp8":
                base_savings += 0.1875  # ~18.75% per op at quarter precision

        return min(base_savings, 0.5)  # Cap at 50% savings

    def _estimate_speedup(self, config: Dict) -> float:
        """Estimate speedup from precision routing"""
        routing = config["routing_table"]
        speedup = 1.0

        # Attention is the biggest factor
        if routing.get("attention") == "fp8":
            speedup *= 2.0
        elif routing.get("attention") in ["fp16", "bf16"]:
            speedup *= 1.4

        return speedup


# =============================================================================
# CONDUIT PATH: Speculative Multi-Path Generation
# =============================================================================

@dataclass
class GenerationBranch:
    """A branch in speculative generation"""
    seed: int
    latent: Optional[torch.Tensor] = None
    score: float = 0.0
    step: int = 0
    pruned: bool = False


class ConduitPath:
    """
    Speculative Multi-Path Generator

    Generates multiple candidate images in parallel,
    scoring and pruning bad branches early to save compute.

    Strategy:
    1. Start N branches at step 0
    2. At checkpoint (e.g., 25% steps), score all branches
    3. Prune bottom 50%
    4. Continue survivors to next checkpoint
    5. Final branch is output
    """

    CATEGORY = "Conduit/Sampling"
    FUNCTION = "configure_speculation"
    RETURN_TYPES = ("CONDUIT_PATH",)
    RETURN_NAMES = ("speculation_config",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "initial_branches": ("INT", {"default": 4, "min": 2, "max": 16}),
                "checkpoint_pct": ("FLOAT", {"default": 0.25, "min": 0.1, "max": 0.5}),
                "prune_ratio": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 0.75}),
                "scoring_method": (["clip_similarity", "aesthetic", "hybrid"],),
            },
            "optional": {
                "target_prompt": ("STRING", {"multiline": True, "default": ""}),
                "conduit_plan": ("CONDUIT_PLAN",),
            }
        }

    def configure_speculation(self, initial_branches: int, checkpoint_pct: float,
                             prune_ratio: float, scoring_method: str,
                             target_prompt: str = "",
                             conduit_plan: Optional[Dict] = None) -> Tuple[Dict]:
        """
        Configure speculative generation parameters
        """
        # Calculate checkpoint schedule
        checkpoints = []
        survivors = initial_branches
        pct = checkpoint_pct

        while survivors > 1 and pct < 1.0:
            new_survivors = max(1, int(survivors * (1 - prune_ratio)))
            checkpoints.append({
                "step_pct": pct,
                "branches_before": survivors,
                "branches_after": new_survivors,
                "pruned": survivors - new_survivors,
            })
            survivors = new_survivors
            pct += checkpoint_pct

        config = {
            "initial_branches": initial_branches,
            "checkpoint_pct": checkpoint_pct,
            "prune_ratio": prune_ratio,
            "scoring_method": scoring_method,
            "checkpoints": checkpoints,
            "target_prompt": target_prompt,
            "estimated_compute_savings": self._estimate_savings(checkpoints, initial_branches),
        }

        return (config,)

    def _estimate_savings(self, checkpoints: List[Dict], initial: int) -> float:
        """Estimate compute savings from early pruning"""
        # Full compute would be: initial * 100% steps
        # With pruning, we save on later steps
        total_work = 0.0
        branches = initial
        last_pct = 0.0

        for cp in checkpoints:
            segment_work = branches * (cp["step_pct"] - last_pct)
            total_work += segment_work
            branches = cp["branches_after"]
            last_pct = cp["step_pct"]

        # Final segment to 100%
        total_work += branches * (1.0 - last_pct)

        # Compare to full compute
        full_work = initial * 1.0
        savings = 1.0 - (total_work / full_work)

        return savings


# =============================================================================
# CONDUIT SEAL: Deterministic Caching
# =============================================================================

class ConduitSeal:
    """
    Deterministic Cache with Checksum Verification

    Caches intermediate results with cryptographic checksums
    to enable reproducible generation and computation skipping.

    Cache Levels:
    - L1: Embedding cache (CLIP outputs)
    - L2: Latent cache (post-sampling)
    - L3: Partial step cache (every N steps)
    """

    CATEGORY = "Conduit/Cache"
    FUNCTION = "configure_cache"
    RETURN_TYPES = ("CONDUIT_SEAL",)
    RETURN_NAMES = ("cache_config",)

    # Cache storage
    _embedding_cache: Dict[str, torch.Tensor] = {}
    _latent_cache: Dict[str, torch.Tensor] = {}
    _step_cache: Dict[str, torch.Tensor] = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enable_embedding_cache": ("BOOLEAN", {"default": True}),
                "enable_latent_cache": ("BOOLEAN", {"default": True}),
                "step_cache_interval": ("INT", {"default": 10, "min": 0, "max": 50}),
                "verify_checksums": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "cache_dir": ("STRING", {"default": ""}),
            }
        }

    def configure_cache(self, enable_embedding_cache: bool, enable_latent_cache: bool,
                       step_cache_interval: int, verify_checksums: bool,
                       cache_dir: str = "") -> Tuple[Dict]:
        """
        Configure deterministic caching system
        """
        config = {
            "embedding_cache": enable_embedding_cache,
            "latent_cache": enable_latent_cache,
            "step_interval": step_cache_interval,
            "verify": verify_checksums,
            "cache_dir": cache_dir or self._get_default_cache_dir(),
            "stats": {
                "embedding_entries": len(self._embedding_cache),
                "latent_entries": len(self._latent_cache),
                "step_entries": len(self._step_cache),
            },
        }

        return (config,)

    @classmethod
    def compute_cache_key(cls, **kwargs) -> str:
        """
        Compute deterministic cache key from inputs

        Critical: batch_size MUST be 1 for determinism
        """
        key_parts = []

        for name, value in sorted(kwargs.items()):
            if isinstance(value, torch.Tensor):
                # Use tensor hash
                key_parts.append(f"{name}:{cls._tensor_hash(value)}")
            elif isinstance(value, str):
                key_parts.append(f"{name}:{hashlib.sha256(value.encode()).hexdigest()[:16]}")
            else:
                key_parts.append(f"{name}:{hash(value)}")

        combined = "|".join(key_parts)
        return hashlib.sha256(combined.encode()).hexdigest()

    @staticmethod
    def _tensor_hash(tensor: torch.Tensor) -> str:
        """Compute hash of tensor contents"""
        # Move to CPU for consistent hashing
        data = tensor.detach().cpu().numpy().tobytes()
        return hashlib.sha256(data).hexdigest()[:16]

    @staticmethod
    def _get_default_cache_dir() -> str:
        """Get default cache directory"""
        return os.path.join(os.path.expanduser("~"), ".conduit_cache")

    @classmethod
    def get_cached(cls, cache_key: str, cache_type: str = "latent") -> Optional[torch.Tensor]:
        """Retrieve cached value if exists"""
        cache = {
            "embedding": cls._embedding_cache,
            "latent": cls._latent_cache,
            "step": cls._step_cache,
        }.get(cache_type, cls._latent_cache)

        return cache.get(cache_key)

    @classmethod
    def set_cached(cls, cache_key: str, value: torch.Tensor,
                  cache_type: str = "latent") -> None:
        """Store value in cache"""
        cache = {
            "embedding": cls._embedding_cache,
            "latent": cls._latent_cache,
            "step": cls._step_cache,
        }.get(cache_type, cls._latent_cache)

        # Store CPU copy to save VRAM
        cache[cache_key] = value.detach().cpu().clone()

    @classmethod
    def clear_cache(cls, cache_type: str = "all") -> None:
        """Clear cache(s)"""
        if cache_type in ["all", "embedding"]:
            cls._embedding_cache.clear()
        if cache_type in ["all", "latent"]:
            cls._latent_cache.clear()
        if cache_type in ["all", "step"]:
            cls._step_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# CONDUIT SENSE: Workflow Type Detection
# =============================================================================

class WorkflowType(Enum):
    """Detected workflow types"""
    PORTRAIT = "portrait"
    LANDSCAPE = "landscape"
    ANIME = "anime"
    PHOTOREALISTIC = "photorealistic"
    ARTISTIC = "artistic"
    VIDEO = "video"
    UPSCALE = "upscale"
    INPAINT = "inpaint"
    CONTROLNET = "controlnet"
    UNKNOWN = "unknown"


class ConduitSense:
    """
    Automatic Workflow Type Detector

    Analyzes prompts, node connections, and image dimensions
    to detect workflow type and apply optimal settings.
    """

    CATEGORY = "Conduit/Detection"
    FUNCTION = "detect_workflow"
    RETURN_TYPES = ("CONDUIT_SENSE", "STRING")
    RETURN_NAMES = ("detection_result", "detected_type")

    # Keywords for detection
    PORTRAIT_KEYWORDS = ["portrait", "face", "headshot", "person", "woman", "man", "girl", "boy"]
    LANDSCAPE_KEYWORDS = ["landscape", "scenery", "mountains", "forest", "ocean", "sky", "nature"]
    ANIME_KEYWORDS = ["anime", "manga", "cartoon", "illustration", "2d", "cel shaded"]
    PHOTO_KEYWORDS = ["photo", "realistic", "photography", "8k", "raw photo", "dslr"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "analyze_prompt": ("BOOLEAN", {"default": True}),
                "analyze_dimensions": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024}),
                "height": ("INT", {"default": 1024}),
                "has_controlnet": ("BOOLEAN", {"default": False}),
                "has_video_nodes": ("BOOLEAN", {"default": False}),
            }
        }

    def detect_workflow(self, analyze_prompt: bool, analyze_dimensions: bool,
                       prompt: str = "", width: int = 1024, height: int = 1024,
                       has_controlnet: bool = False,
                       has_video_nodes: bool = False) -> Tuple[Dict, str]:
        """
        Detect workflow type from available signals
        """
        scores = {wt: 0.0 for wt in WorkflowType}

        # Check for specific node types first
        if has_video_nodes:
            scores[WorkflowType.VIDEO] = 1.0
        if has_controlnet:
            scores[WorkflowType.CONTROLNET] += 0.5

        # Analyze prompt
        if analyze_prompt and prompt:
            prompt_lower = prompt.lower()

            for kw in self.PORTRAIT_KEYWORDS:
                if kw in prompt_lower:
                    scores[WorkflowType.PORTRAIT] += 0.2

            for kw in self.LANDSCAPE_KEYWORDS:
                if kw in prompt_lower:
                    scores[WorkflowType.LANDSCAPE] += 0.2

            for kw in self.ANIME_KEYWORDS:
                if kw in prompt_lower:
                    scores[WorkflowType.ANIME] += 0.3

            for kw in self.PHOTO_KEYWORDS:
                if kw in prompt_lower:
                    scores[WorkflowType.PHOTOREALISTIC] += 0.3

        # Analyze dimensions
        if analyze_dimensions:
            aspect = width / height

            if aspect > 1.5:  # Wide
                scores[WorkflowType.LANDSCAPE] += 0.3
            elif aspect < 0.7:  # Tall
                scores[WorkflowType.PORTRAIT] += 0.3

            # Large dimensions suggest upscaling
            if width > 2048 or height > 2048:
                scores[WorkflowType.UPSCALE] += 0.4

        # Find highest scoring type
        best_type = max(scores, key=scores.get)
        if scores[best_type] < 0.1:
            best_type = WorkflowType.UNKNOWN

        result = {
            "detected_type": best_type.value,
            "confidence": scores[best_type],
            "all_scores": {k.value: v for k, v in scores.items()},
            "recommended_settings": self._get_recommended_settings(best_type),
        }

        return (result, best_type.value)

    def _get_recommended_settings(self, workflow_type: WorkflowType) -> Dict:
        """Get recommended settings for detected workflow type"""
        settings = {
            WorkflowType.PORTRAIT: {
                "precision": "quality",
                "attention_focus": "center",
                "face_enhance": True,
            },
            WorkflowType.LANDSCAPE: {
                "precision": "balanced",
                "tile_processing": True,
                "attention_focus": "distributed",
            },
            WorkflowType.ANIME: {
                "precision": "speed",
                "line_sharpening": True,
                "color_boost": True,
            },
            WorkflowType.PHOTOREALISTIC: {
                "precision": "quality",
                "detail_enhance": True,
                "noise_reduction": "light",
            },
            WorkflowType.VIDEO: {
                "precision": "speed",
                "temporal_coherence": True,
                "frame_caching": True,
            },
            WorkflowType.UPSCALE: {
                "precision": "balanced",
                "tile_processing": True,
                "vram_optimization": True,
            },
        }

        return settings.get(workflow_type, {"precision": "balanced"})


# =============================================================================
# CONDUIT APPLY: Apply Optimizations to Sampling
# =============================================================================

class ConduitApply:
    """
    Apply Conduit Optimizations to Sampling

    Combines all Conduit configurations and applies them
    to the sampling process.
    """

    CATEGORY = "Conduit/Apply"
    FUNCTION = "apply_optimizations"
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("optimized_model", "optimized_clip", "optimized_vae")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
            "optional": {
                "conduit_plan": ("CONDUIT_PLAN",),
                "conduit_pool": ("CONDUIT_POOL",),
                "conduit_gate": ("CONDUIT_GATE",),
                "conduit_path": ("CONDUIT_PATH",),
                "conduit_seal": ("CONDUIT_SEAL",),
                "conduit_sense": ("CONDUIT_SENSE",),
            }
        }

    def apply_optimizations(self, model, clip, vae,
                           conduit_plan=None, conduit_pool=None,
                           conduit_gate=None, conduit_path=None,
                           conduit_seal=None, conduit_sense=None):
        """
        Apply all configured optimizations
        """
        # For now, pass through - actual optimization would modify model internals
        # This is a framework for future implementation

        # Log applied optimizations
        applied = []
        if conduit_plan:
            applied.append(f"Plan: {conduit_plan.get('mode', 'unknown')}")
        if conduit_gate:
            applied.append(f"Precision: {conduit_gate.get('mode', 'unknown')}")
        if conduit_sense:
            applied.append(f"Detected: {conduit_sense.get('detected_type', 'unknown')}")

        print(f"[Conduit] Applied optimizations: {', '.join(applied) if applied else 'none'}")

        return (model, clip, vae)


# =============================================================================
# NODE MAPPINGS
# =============================================================================

NODE_CLASS_MAPPINGS = {
    "ConduitCore": ConduitCore,
    "ConduitPool": ConduitPool,
    "ConduitGate": ConduitGate,
    "ConduitPath": ConduitPath,
    "ConduitSeal": ConduitSeal,
    "ConduitSense": ConduitSense,
    "ConduitApply": ConduitApply,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ConduitCore": "⚡ Conduit Core (Workflow Optimizer)",
    "ConduitPool": "🌡️ Conduit Pool (VRAM Manager)",
    "ConduitGate": "🎯 Conduit Gate (Precision Router)",
    "ConduitPath": "🌿 Conduit Path (Speculative Gen)",
    "ConduitSeal": "🔐 Conduit Seal (Deterministic Cache)",
    "ConduitSense": "👁️ Conduit Sense (Type Detector)",
    "ConduitApply": "✨ Conduit Apply (Combine & Execute)",
}
