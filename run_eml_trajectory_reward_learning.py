"""
Compatibility entrypoint for trajectory reward learning.

This wraps the implemented trajectory-reward-learning pass in
`run_eml_steering_reward_alignment_audit.py` so downstream workflows can
invoke the experiment with the requested filename.
"""

from run_eml_steering_reward_alignment_audit import main


if __name__ == "__main__":
    main()

