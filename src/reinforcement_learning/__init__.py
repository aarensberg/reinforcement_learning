"""Agent DQN / Double DQN pour le trading BTC/USDT horaire avec Gym Trading Env."""


def main() -> None:
    """Point d'entrée de la commande `reinforcement-learning`."""
    from .cli import main as cli_main

    cli_main()
