# asset_contribution_analyzer
Motor em Python para atribuição de performance e contribuição por ativo. Cruza posições, preços, proventos e benchmark, calcula contribuição marginal, retorno ativo e efeitos de alocação e seleção (Brinson), e gera tabelas no console, relatórios em Excel e gráficos com Matplotlib e Plotly.
import logging
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output_attribution")


def build_sample_datasets() -> Dict[str, pd.DataFrame]:
    """Gera bases de exemplo diárias para posições, preços, proventos e benchmark."""
    dates = pd.bdate_range(start="2026-01-02", end="2026-03-31")
    rng = np.random.default_rng(42)

    assets = [
        ("PETR4", "Ações", 0.22, 0.20, 38.0),
        ("VALE3", "Ações", 0.20, 0.25, 62.0),
        ("ITUB4", "Ações", 0.18, 0.15, 34.0),
        ("NTNB2035", "Renda Fixa", 0.25, 0.20, 1020.0),
        ("CAIXA_CDI", "Caixa", 0.15, 0.20, 100.0),
    ]

    benchmark_class_weights = {
        "Ações": 0.60,
        "Renda Fixa": 0.20,
        "Caixa": 0.20,
    }

    position_rows = []
    price_rows = []
    dividend_rows = []

    initial_nav = 1_000_000.0
    quantities: Dict[str, float] = {}

    for ticker, asset_class, port_w, _, start_price in assets:
        quantities[ticker] = (initial_nav * port_w) / start_price

    current_prices: Dict[str, float] = {
        ticker: start_price for ticker, _, _, _, start_price in assets
    }

    for idx, dt in enumerate(dates):
        for ticker, asset_class, port_w, bench_w, _ in assets:
            if idx > 0:
                if ticker == "CAIXA_CDI":
                    daily_ret = 0.00045
                elif ticker == "NTNB2035":
                    daily_ret = rng.normal(0.0004, 0.0025)
                else:
                    daily_ret = rng.normal(0.0007, 0.011)
                current_prices[ticker] = round(current_prices[ticker] * (1.0 + daily_ret), 4)

            div_per_share = 0.0
            if ticker == "PETR4" and idx == 25:
                div_per_share = 0.85
            elif ticker == "ITUB4" and idx == 40:
                div_per_share = 0.42

            market_value = quantities[ticker] * current_prices[ticker]

            position_rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "asset_class": asset_class,
                    "quantity": quantities[ticker],
                    "price": current_prices[ticker],
                    "market_value": market_value,
                    "benchmark_weight": bench_w,
                }
            )
            price_rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "close_price": current_prices[ticker],
                }
            )
            if div_per_share > 0:
                dividend_rows.append(
                    {
                        "date": dt,
                        "ticker": ticker,
                        "dividend_per_share": div_per_share,
                    }
                )

    bench_ret_series = []
    for idx, dt in enumerate(dates):
        if idx == 0:
            b_ret = 0.0
        else:
            r_eq = rng.normal(0.0005, 0.0095)
            r_rf = rng.normal(0.00035, 0.0020)
            r_cdi = 0.00045
            b_ret = (
                benchmark_class_weights["Ações"] * r_eq
                + benchmark_class_weights["Renda Fixa"] * r_rf
                + benchmark_class_weights["Caixa"] * r_cdi
            )
        bench_ret_series.append({"date": dt, "benchmark_return": b_ret})

    return {
        "positions": pd.DataFrame(position_rows),
        "prices": pd.DataFrame(price_rows),
        "dividends": pd.DataFrame(dividend_rows),
        "benchmark": pd.DataFrame(bench_ret_series),
    }


def align_and_compute_returns(
    positions: pd.DataFrame,
    prices: pd.DataFrame,
    dividends: pd.DataFrame,
    benchmark: pd.DataFrame,
) -> pd.DataFrame:
    """Alinha séries por data e ativo e calcula retornos e contribuições diárias."""
    if positions.empty or prices.empty or benchmark.empty:
        raise ValueError("As tabelas de posições, preços e benchmark não podem estar vazias.")

    pos = positions.copy()
    prc = prices.copy()
    bench = benchmark.copy()

    pos["date"] = pd.to_datetime(pos["date"]).dt.normalize()
    prc["date"] = pd.to_datetime(prc["date"]).dt.normalize()
    bench["date"] = pd.to_datetime(bench["date"]).dt.normalize()

    if dividends is not None and not dividends.empty:
        div = dividends.copy()
        div["date"] = pd.to_datetime(div["date"]).dt.normalize()
        div_agg = (
            div.groupby(["date", "ticker"], as_index=False)["dividend_per_share"]
            .sum()
        )
    else:
        div_agg = pd.DataFrame(columns=["date", "ticker", "dividend_per_share"])

    df = pd.merge(
        pos,
        prc[["date", "ticker", "close_price"]],
        on=["date", "ticker"],
        how="left",
    )
    df = pd.merge(df, div_agg, on=["date", "ticker"], how="left")
    df["dividend_per_share"] = df["dividend_per_share"].fillna(0.0)

    df["effective_price"] = np.where(
        df["close_price"].notna(), df["close_price"], df["price"]
    )
    df["market_value"] = df["quantity"] * df["effective_price"]

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    df["prev_price"] = df.groupby("ticker")["effective_price"].shift(1)
    df["asset_return"] = np.where(
        df["prev_price"].notna() & (df["prev_price"] > 0),
        (df["effective_price"] - df["prev_price"] + df["dividend_per_share"])
        / df["prev_price"],
        0.0,
    )

    df["prev_market_value"] = df.groupby("ticker")["market_value"].shift(1)
    daily_prev_nav = (
        df.groupby("date", as_index=False)["prev_market_value"]
        .sum()
        .rename(columns={"prev_market_value": "portfolio_prev_nav"})
    )
    df = pd.merge(df, daily_prev_nav, on="date", how="left")

    df["start_weight"] = np.where(
        df["portfolio_prev_nav"] > 0,
        df["prev_market_value"] / df["portfolio_prev_nav"],
        0.0,
    )

    df["contribution"] = df["start_weight"] * df["asset_return"]

    bench = bench.sort_values("date").drop_duplicates(subset=["date"])
    df = pd.merge(df, bench[["date", "benchmark_return"]], on="date", how="left")
    df["benchmark_return"] = df["benchmark_return"].fillna(0.0)

    logger.info(
        "Séries alinhadas com sucesso: %d linhas e %d ativos.",
        len(df),
        df["ticker"].nunique(),
    )
    return df


def compute_asset_contribution(aligned_df: pd.DataFrame) -> pd.DataFrame:
    """Consolida retorno, contribuição acumulada e impacto marginal por ativo."""
    grouped = (
        aligned_df.groupby(["ticker", "asset_class"], as_index=False)
        .agg(
            avg_weight=("start_weight", "mean"),
            total_contribution=("contribution", "sum"),
            compounded_asset_return=(
                "asset_return",
                lambda s: float(np.prod(1.0 + s) - 1.0),
            ),
            total_dividends_per_share=("dividend_per_share", "sum"),
            start_price=("effective_price", "first"),
            end_price=("effective_price", "last"),
        )
    )

    total_portfolio_contrib = grouped["total_contribution"].sum()
    grouped["share_of_total_gain_pct"] = np.where(
        abs(total_portfolio_contrib) > 1e-12,
        (grouped["total_contribution"] / total_portfolio_contrib) * 100.0,
        0.0,
    )
    grouped["marginal_impact_bps"] = grouped["total_contribution"] * 10_000.0

    return grouped.sort_values("total_contribution", ascending=False).reset_index(drop=True)


def compute_brinson_attribution(aligned_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula efeitos de Alocação, Seleção e Interação por classe de ativo."""
    daily_port = (
        aligned_df.groupby("date", as_index=False)
        .agg(
            port_ret=("contribution", "sum"),
            bench_ret=("benchmark_return", "first"),
        )
    )
    total_port_ret = float(np.prod(1.0 + daily_port["port_ret"]) - 1.0)
    total_bench_ret = float(np.prod(1.0 + daily_port["bench_ret"]) - 1.0)

    class_df = (
        aligned_df.groupby("asset_class", as_index=False)
        .agg(
            w_p=("start_weight", "mean"),
            w_b=("benchmark_weight", "mean"),
            r_p=("asset_return", lambda s: float(np.prod(1.0 + s) - 1.0)),
            contrib_p=("contribution", "sum"),
        )
    )

    class_df["r_p_weighted"] = np.where(
        class_df["w_p"] > 1e-9,
        class_df["contrib_p"] / class_df["w_p"],
        class_df["r_p"],
    )
    class_df["r_b_class"] = total_bench_ret

    class_df["allocation_effect"] = (class_df["w_p"] - class_df["w_b"]) * (
        class_df["r_b_class"] - total_bench_ret
    )
    class_df["selection_effect"] = class_df["w_b"] * (
        class_df["r_p_weighted"] - class_df["r_b_class"]
    )
    class_df["interaction_effect"] = (class_df["w_p"] - class_df["w_b"]) * (
        class_df["r_p_weighted"] - class_df["r_b_class"]
    )
    class_df["total_active_effect"] = (
        class_df["allocation_effect"]
        + class_df["selection_effect"]
        + class_df["interaction_effect"]
    )

    active_return = total_port_ret - total_bench_ret
    sum_effects = class_df["total_active_effect"].sum()
    if abs(sum_effects) > 1e-12:
        scale_factor = active_return / sum_effects
        class_df["allocation_effect"] *= scale_factor
        class_df["selection_effect"] *= scale_factor
        class_df["interaction_effect"] *= scale_factor
        class_df["total_active_effect"] = (
            class_df["allocation_effect"]
            + class_df["selection_effect"]
            + class_df["interaction_effect"]
        )

    logger.info(
        "Retorno Portfólio: %.2f%% | Benchmark: %.2f%% | Retorno Ativo: %.2f%%",
        total_port_ret * 100.0,
        total_bench_ret * 100.0,
        active_return * 100.0,
    )
    return class_df.sort_values("total_active_effect", ascending=False).reset_index(drop=True)


def compute_cumulative_timeseries(aligned_df: pd.DataFrame) -> pd.DataFrame:
    """Gera série acumulada de retorno do portfólio, benchmark e excesso de retorno."""
    daily = (
        aligned_df.groupby("date", as_index=False)
        .agg(
            port_daily_ret=("contribution", "sum"),
            bench_daily_ret=("benchmark_return", "first"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["port_cum_return"] = np.cumprod(1.0 + daily["port_daily_ret"]) - 1.0
    daily["bench_cum_return"] = np.cumprod(1.0 + daily["bench_daily_ret"]) - 1.0
    daily["active_cum_return"] = daily["port_cum_return"] - daily["bench_cum_return"]
    return daily


def print_analytics_tables(
    asset_df: pd.DataFrame,
    attribution_df: pd.DataFrame,
    timeseries_df: pd.DataFrame,
) -> None:
    """Exibe tabelas analíticas formatadas no console."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)

    print("\n=== CONTRIBUIÇÃO POR ATIVO ===")
    disp_assets = asset_df.copy()
    for col in ["avg_weight", "total_contribution", "compounded_asset_return"]:
        disp_assets[col] = (disp_assets[col] * 100.0).round(2)
    disp_assets["share_of_total_gain_pct"] = disp_assets["share_of_total_gain_pct"].round(2)
    disp_assets["marginal_impact_bps"] = disp_assets["marginal_impact_bps"].round(1)
    print(disp_assets.to_string(index=False))

    print("\n=== ATRIBUIÇÃO DE PERFORMANCE (ALOCAÇÃO VS. SELEÇÃO) ===")
    disp_attr = attribution_df[
        [
            "asset_class",
            "w_p",
            "w_b",
            "allocation_effect",
            "selection_effect",
            "interaction_effect",
            "total_active_effect",
        ]
    ].copy()
    for col in [
        "w_p",
        "w_b",
        "allocation_effect",
        "selection_effect",
        "interaction_effect",
        "total_active_effect",
    ]:
        disp_attr[col] = (disp_attr[col] * 100.0).round(2)
    print(disp_attr.to_string(index=False))

    if not timeseries_df.empty:
        last_row = timeseries_df.iloc[-1]
        print(
            f"\nResumo Final ({last_row['date'].strftime('%Y-%m-%d')}): "
            f"Portfólio = {last_row['port_cum_return']*100:.2f}% | "
            f"Benchmark = {last_row['bench_cum_return']*100:.2f}% | "
            f"Retorno Ativo = {last_row['active_cum_return']*100:.2f}%"
        )


def export_excel_report(
    output_dir: Path,
    asset_df: pd.DataFrame,
    attribution_df: pd.DataFrame,
    timeseries_df: pd.DataFrame,
) -> Path:
    """Exporta relatório analítico em planilha Excel (.xlsx)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    excel_path = output_dir / "atribuicao_performance.xlsx"

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        asset_df.to_excel(writer, sheet_name="Contribuicao_Ativos", index=False)
        attribution_df.to_excel(writer, sheet_name="Atribuicao_Classes", index=False)
        timeseries_df.to_excel(writer, sheet_name="Serie_Acumulada", index=False)

    logger.info("Relatório Excel salvo em: %s", excel_path)
    return excel_path


def generate_charts(
    output_dir: Path,
    asset_df: pd.DataFrame,
    attribution_df: pd.DataFrame,
    timeseries_df: pd.DataFrame,
    show_inline: bool = True,
) -> None:
    """Gera gráficos estáticos (Matplotlib) e interativos (Plotly)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    colors = [
        "#2e7d32" if val >= 0 else "#c62828"
        for val in asset_df["total_contribution"]
    ]
    axes[0].barh(
        asset_df["ticker"],
        asset_df["total_contribution"] * 100.0,
        color=colors,
    )
    axes[0].invert_yaxis()
    axes[0].set_title("Contribuição ao Retorno por Ativo (%)")
    axes[0].set_xlabel("Contribuição (%)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].plot(
        timeseries_df["date"],
        timeseries_df["port_cum_return"] * 100.0,
        label="Portfólio",
        linewidth=2,
    )
    axes[1].plot(
        timeseries_df["date"],
        timeseries_df["bench_cum_return"] * 100.0,
        label="Benchmark",
        linewidth=2,
        linestyle="--",
    )
    axes[1].set_title("Retorno Acumulado: Portfólio vs. Benchmark (%)")
    axes[1].set_ylabel("Retorno Acumulado (%)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    mpl_path = output_dir / "performance_overview.png"
    plt.savefig(mpl_path, dpi=150)
    if show_inline:
        plt.show()
    plt.close(fig)

    fig_plotly = go.Figure()
    fig_plotly.add_trace(
        go.Bar(
            name="Efeito Alocação (%)",
            x=attribution_df["asset_class"],
            y=attribution_df["allocation_effect"] * 100.0,
        )
    )
    fig_plotly.add_trace(
        go.Bar(
            name="Efeito Seleção (%)",
            x=attribution_df["asset_class"],
            y=attribution_df["selection_effect"] * 100.0,
        )
    )
    fig_plotly.update_layout(
        title="Atribuição de Performance por Classe de Ativo (Alocação vs. Seleção)",
        xaxis_title="Classe de Ativo",
        yaxis_title="Impacto no Retorno Ativo (%)",
        barmode="group",
    )
    html_path = output_dir / "atribuicao_brinson.html"
    fig_plotly.write_html(str(html_path))
    if show_inline:
        fig_plotly.show()

    logger.info("Gráficos salvos em %s e %s", mpl_path, html_path)


def run_attribution_engine() -> None:
    """Executa o pipeline completo de atribuição de performance."""
    datasets = build_sample_datasets()

    aligned_df = align_and_compute_returns(
        positions=datasets["positions"],
        prices=datasets["prices"],
        dividends=datasets["dividends"],
        benchmark=datasets["benchmark"],
    )

    asset_df = compute_asset_contribution(aligned_df)
    attribution_df = compute_brinson_attribution(aligned_df)
    timeseries_df = compute_cumulative_timeseries(aligned_df)

    print_analytics_tables(
        asset_df=asset_df,
        attribution_df=attribution_df,
        timeseries_df=timeseries_df,
    )
    export_excel_report(
        output_dir=OUTPUT_DIR,
        asset_df=asset_df,
        attribution_df=attribution_df,
        timeseries_df=timeseries_df,
    )
    generate_charts(
        output_dir=OUTPUT_DIR,
        asset_df=asset_df,
        attribution_df=attribution_df,
        timeseries_df=timeseries_df,
        show_inline=True,
    )


run_attribution_engine()
