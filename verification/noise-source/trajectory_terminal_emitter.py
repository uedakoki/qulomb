"""Specialize the existing offline CubeCL compiler fixture for trajectory leaves."""

from pathlib import Path

HERE = Path(__file__).resolve().parent


def _overlay() -> str:
    scaffold = HERE.joinpath("offline_density_observable.rs").read_text()
    _, rest = scaffold.split("    use crate::kernels::pauli_expectation::{\n", 1)
    irrelevant, _ = rest.split("    };\n", 1)
    scaffold = scaffold.replace(
        "    use crate::kernels::pauli_expectation::{\n" + irrelevant + "    };\n", "", 1
    )
    # Retain the exact audited MSL/PTX configuration and emitter macro.
    start = scaffold.index("            macro_rules! emit {")
    end = scaffold.index("\n            }\n", start) + len("\n            }\n")
    prefix = (
        scaffold[:end]
        .replace("density_observable", "trajectory_terminal")
        .replace("DENSITY_OBSERVABLE", "TRAJECTORY_TERMINAL")
        .replace("kernels/density.rs", "kernels/trajectory.rs")
        .replace("density observable compile-only", "trajectory terminal compile-only")
    )
    return (
        prefix
        + """\
            use trajectory_probability_tree_leaves_kernel::TrajectoryProbabilityTreeLeavesKernel;
            use trajectory_probability_tree_level_kernel::TrajectoryProbabilityTreeLevelKernel;
            use sample_trajectory_outcome_kernel::SampleTrajectoryOutcomeKernel;
            emit!("trajectory-leaves", TrajectoryProbabilityTreeLeavesKernel, 32,
                b(), b(), b(), ());
            emit!("trajectory-level", TrajectoryProbabilityTreeLevelKernel, 32, b(), (), ());
            emit!("trajectory-pick", SampleTrajectoryOutcomeKernel, 1, b(), b(), (), ());
        }
    }
}
"""
    )


if __name__ == "__main__":
    print(_overlay(), end="")
