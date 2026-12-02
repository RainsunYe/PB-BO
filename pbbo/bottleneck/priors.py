"""BOOM benchmark and hardware counter priors."""

# ── HPM fields retained in current phase ──────────────────────────────────
HPM_RETAINED_FIELDS = [
    "rob_blocked", "physreg_stall", "lsq_blocked",
    "dcache_miss", "mshr_full", "load_stall", "store_stall",
]

# ===========================================================================
#  STATIC PRIOR (global, fixed — provided to LLM prompt, never per-config)
# ===========================================================================

# ── A. Fixed HPM → Parameter Semantics ────────────────────────────────────
HPM_PARAM_SEMANTICS = {
    "rob_blocked": {
        "supports": ["numRobEntries"],
    },
    "physreg_stall": {
        "supports_int": ["numIntPhysRegisters"],
        "supports_fp": ["numFpPhysRegisters"],
    },
    "lsq_blocked": {
        "supports": ["numLdqEntries", "numStqEntries"],
    },
    "dcache_miss": {
        "supports": ["DCacheWay", "numDCacheBanks", "DCacheMSHR"],
    },
    "mshr_full": {
        "supports": ["DCacheMSHR"],
    },
    "load_stall": {
        "supports": ["numLdqEntries", "MemIssueWidth", "MemNumEntries", "DCacheMSHR"],
    },
    "store_stall": {
        "supports": ["numStqEntries", "MemIssueWidth", "MemNumEntries", "DCacheMSHR"],
    },
}

# ── B. Benchmark → Workload Description ──────────────────────────────────
BENCHMARK_WORKLOAD_DESCRIPTIONS = {
    "Dhrystone": "integer/control-oriented workload; typically more sensitive to ROB and integer rename pressure than memory-side pressure.",
    "median": "integer/window-oriented workload; typically sensitive to window capacity and integer rename pressure.",
    "mm": "floating-point plus memory-oriented workload; typically sensitive to FP rename pressure and memory-side bottlenecks.",
    "multiply": "integer execution-oriented workload; typically sensitive to integer-side execution and window pressure.",
    "qsort": "integer/control workload with visible memory behavior; usually dominated by integer/window pressure, with possible memory-side contribution.",
    "rsort": "integer workload with visible memory pressure; may involve rename, ROB, LSQ, and memory-side bottlenecks together.",
    "spmv": "floating-point plus memory-heavy workload; often exposes FP rename pressure and memory backend limitations.",
    "towers": "integer/window-oriented workload; usually dominated by ROB and integer rename pressure.",
    "vvadd": "integer plus memory-visible workload; may expose ROB/rename pressure together with memory-side effects.",
}

# ── C. Benchmark → Related Retained HPM Subset + Association Strength ────
BENCHMARK_HPM_METADATA = {
    "Dhrystone": {
        "related_hpm_subset": ["rob_blocked", "physreg_stall"],
        "association_strength": {
            "rob_blocked": 1.0,
            "physreg_stall": 1.0,
        },
    },
    "median": {
        "related_hpm_subset": ["rob_blocked", "physreg_stall"],
        "association_strength": {
            "rob_blocked": 1.0,
            "physreg_stall": 1.0,
        },
    },
    "mm": {
        "related_hpm_subset": ["physreg_stall", "rob_blocked", "dcache_miss", "mshr_full", "load_stall", "store_stall"],
        "association_strength": {
            "physreg_stall": 1.0,
            "rob_blocked": 0.8,
            "dcache_miss": 0.8,
            "mshr_full": 1.0,
            "load_stall": 1.0,
            "store_stall": 0.8,
        },
    },
    "multiply": {
        "related_hpm_subset": ["rob_blocked", "physreg_stall"],
        "association_strength": {
            "rob_blocked": 0.9,
            "physreg_stall": 0.8,
        },
    },
    "qsort": {
        "related_hpm_subset": ["rob_blocked", "physreg_stall", "dcache_miss", "load_stall", "store_stall"],
        "association_strength": {
            "rob_blocked": 1.0,
            "physreg_stall": 0.8,
            "dcache_miss": 0.6,
            "load_stall": 0.6,
            "store_stall": 0.5,
        },
    },
    "rsort": {
        "related_hpm_subset": ["rob_blocked", "physreg_stall", "lsq_blocked", "dcache_miss", "mshr_full", "load_stall", "store_stall"],
        "association_strength": {
            "rob_blocked": 0.8,
            "physreg_stall": 0.8,
            "lsq_blocked": 0.8,
            "dcache_miss": 0.8,
            "mshr_full": 0.9,
            "load_stall": 1.0,
            "store_stall": 0.8,
        },
    },
    "spmv": {
        "related_hpm_subset": ["physreg_stall", "rob_blocked", "lsq_blocked", "dcache_miss", "mshr_full", "load_stall", "store_stall"],
        "association_strength": {
            "physreg_stall": 1.0,
            "rob_blocked": 0.8,
            "lsq_blocked": 0.7,
            "dcache_miss": 0.8,
            "mshr_full": 1.0,
            "load_stall": 1.0,
            "store_stall": 0.8,
        },
    },
    "towers": {
        "related_hpm_subset": ["rob_blocked", "physreg_stall"],
        "association_strength": {
            "rob_blocked": 1.0,
            "physreg_stall": 1.0,
        },
    },
    "vvadd": {
        "related_hpm_subset": ["rob_blocked", "physreg_stall", "dcache_miss", "mshr_full", "load_stall", "store_stall"],
        "association_strength": {
            "rob_blocked": 0.9,
            "physreg_stall": 0.8,
            "dcache_miss": 0.7,
            "mshr_full": 0.8,
            "load_stall": 0.9,
            "store_stall": 0.7,
        },
    },
}
