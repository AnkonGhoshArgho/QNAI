import argparse
import sys

from qnli_v3 import cli as engine


def _brand(parser):
    parser.prog = parser.prog.replace("qnli-v3", "qnai", 1)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                _brand(child)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["final-study"]:
        from .final_study import main as final_main
        return final_main(arguments[1:])
    if arguments[:1] == ["crossover"]:
        from .crossover import main as crossover_main
        return crossover_main(arguments[1:])
    if arguments[:1] == ["builder-study"]:
        from .builder_study import main as builder_main
        return builder_main(arguments[1:])
    if arguments[:1] == ["provable-study"]:
        from .provable_study import main as provable_main
        return provable_main(arguments[1:])
    if arguments[:1] == ["certified-study"]:
        from .certified_study import main as certified_main
        return certified_main(arguments[1:])
    if arguments[:1] != ["verify"] and any(value in ("-h", "--help") for value in arguments):
        parser = engine._parser()
        _brand(parser)
        parser.description = "QNAI - Quantum Native Adaptive Index"
        parser.parse_args(arguments)
        return 0
    return engine.main(arguments)
