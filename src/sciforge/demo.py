"""Run with: python -m sciforge.demo"""
from .environment import HeatInverseTask, evaluate_proposal
from .physics import HeatProblem


def main() -> None:
    task = HeatInverseTask.from_problem(HeatProblem(conductivity=3.0))
    print("Public task:", task.public_prompt())
    for proposal in [0.2, 1.0, 3.0, 6.0, float("nan")]:
        print(f"k={proposal}: {evaluate_proposal(task, proposal)}")


if __name__ == "__main__":
    main()
