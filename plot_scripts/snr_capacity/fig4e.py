"""Figure 4e analogue: n-WTA with dendritic noise sigma=0.3 and SNR capacity."""

from common import capacity_main


if __name__ == "__main__":
    capacity_main(0.3, "fig4e.pdf", r"Dendritic noise ($\sigma=0.3$)")
