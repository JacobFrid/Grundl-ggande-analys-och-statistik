"""Modul för fördjupad analys och visualisering av hälsostudiedata."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def compute_descriptive_stats(
    df: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Beräknar medelvärde, median, min och max för angivna numeriska kolumner.

    Args:
        df: DataFrame med hälsodata.
        columns: Lista med kolumnnamn som ska summeras.

    Returns:
        DataFrame med statistiska mått avrundade till två decimaler.
    """
    return df[columns].agg(["mean", "median", "min", "max"]).round(2)


def simulate_disease_prevalence(
    df: pd.DataFrame, n_simulations: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Simulerar sjukdomsförekomst med binomialfördelning baserat på empirisk andel.

    Args:
        df: DataFrame som innehåller kolumnen 'disease' (0/1).
        n_simulations: Antal simulerade individer.
        seed: Slumpfrö för reproducerbarhet.

    Returns:
        Ordbok med verklig andel, simulerad andel och skillnad.
    """
    actual_rate = float(df["disease"].mean())
    rng = np.random.default_rng(seed)
    simulated = rng.binomial(n=1, p=actual_rate, size=n_simulations)
    simulated_rate = float(simulated.mean())
    return {
        "actual_rate": actual_rate,
        "simulated_rate": simulated_rate,
        "difference": simulated_rate - actual_rate,
    }


class HealthAnalyzer:
    """Analysklass för hälsostudiedata med linjär algebra och visualisering."""

    def __init__(self, df: pd.DataFrame) -> None:
        """Initierar HealthAnalyzer med ett dataset.

        Args:
            df: DataFrame med kolumner som age, sex, height, weight,
                systolic_bp, cholesterol, smoker och disease.
        """
        self.df = df.copy()
        sns.set_theme(style="whitegrid")

    def fit_linear_regression(
        self, feature: str, target: str = "systolic_bp"
    ) -> dict[str, object]:
        """Anpassar en enkel linjär regression med matriser/vektorer (X -> y).

        Args:
            feature: Namn på förklarande variabel (kolumn i df).
            target: Namn på målvariabel (standard 'systolic_bp').

        Returns:
            Ordbok med tränad modell, lutning (koefficient), intercept, R2 och RMSE.
        """
        clean_df = self.df[[feature, target]].dropna()
        X: np.ndarray = clean_df[[feature]].to_numpy(dtype=float)
        y: np.ndarray = clean_df[target].to_numpy(dtype=float)

        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)

        return {
            "model": model,
            "slope": float(model.coef_[0]),
            "intercept": float(model.intercept_),
            "r2": float(r2_score(y, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
            "X": X,
            "y": y,
            "y_pred": y_pred,
        }

    def run_pca(
        self, columns: list[str], n_components: int = 2
    ) -> tuple[np.ndarray, PCA, pd.DataFrame]:
        """Utför standardisering och PCA på numeriska variabler.

        Args:
            columns: Lista med numeriska kolumner.
            n_components: Antal huvudkomponenter att behålla.

        Returns:
            Tuple med (projicerad matris X_pca, anpassat PCA-objekt,
            DataFrame med laddningar per variabel).
        """
        clean_df = self.df[columns].dropna()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(clean_df.to_numpy(dtype=float))

        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X_scaled)

        loadings = pd.DataFrame(
            pca.components_.T,
            index=columns,
            columns=[f"PC{i + 1}" for i in range(n_components)],
        ).round(3)

        return X_pca, pca, loadings

    def plot_bp_vs_age_and_disease_by_sex(self) -> None:
        """Ritar blodtryck mot ålder med regressionslinje samt sjukdom per kön."""
        reg = self.fit_linear_regression(feature="age", target="systolic_bp")

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

        # graf 1: spridningsdiagram + linjär regression 
        sns.scatterplot(
            data=self.df,
            x="age",
            y="systolic_bp",
            hue="disease",
            alpha=0.65,
            palette={0: "#4C72B0", 1: "#DD8452"},
            ax=axes[0],
        )
        sort_idx = np.argsort(reg["X"][:, 0])
        axes[0].plot(
            reg["X"][sort_idx, 0],
            reg["y_pred"][sort_idx],
            color="black",
            linewidth=2.2,
            label=f"Linjär fit (R²={reg['r2']:.2f})",
        )
        axes[0].set_title("Systoliskt blodtryck mot ålder")
        axes[0].set_xlabel("Ålder (år)")
        axes[0].set_ylabel("Systoliskt blodtryck (mmHg)")
        axes[0].legend(title="Sjukdom (0/1)")

        # graf 2: sjukdomsförekomst (%) per kön
        disease_by_sex = (
            self.df.groupby("sex")["disease"].mean().mul(100).reset_index()
        )
        sns.barplot(
            data=disease_by_sex,
            x="sex",
            y="disease",
            palette="Set2",
            ax=axes[1],
        )
        for idx, row in disease_by_sex.iterrows():
            axes[1].text(
                idx,
                row["disease"] + 0.3,
                f"{row['disease']:.1f}%",
                ha="center",
                fontweight="bold",
            )
        axes[1].set_title("Andel med sjukdom per kön")
        axes[1].set_xlabel("Kön (F = Kvinna, M = Man)")
        axes[1].set_ylabel("Andel med sjukdom (%)")
        axes[1].set_ylim(0, max(disease_by_sex["disease"]) * 1.25)

        plt.tight_layout()
        plt.show()

    def plot_pca(self, X_pca: np.ndarray, pca: PCA) -> None:
        """Visualiserar deltagarna i de två första huvudkomponenterna (PC1 vs PC2).

        Args:
            X_pca: Matris med koordinater i PC-rummet.
            pca: Anpassat PCA-objekt för förklarad varians.
        """
        pca_df = pd.DataFrame(
            {
                "PC1": X_pca[:, 0],
                "PC2": X_pca[:, 1],
                "disease": self.df["disease"].astype(str),
            }
        )
        var1 = pca.explained_variance_ratio_[0] * 100
        var2 = pca.explained_variance_ratio_[1] * 100

        plt.figure(figsize=(8, 6))
        sns.scatterplot(
            data=pca_df,
            x="PC1",
            y="PC2",
            hue="disease",
            alpha=0.7,
            palette={"0": "#4C72B0", "1": "#C44E52"},
        )
        plt.axhline(0, color="gray", linestyle=":", linewidth=1)
        plt.axvline(0, color="gray", linestyle=":", linewidth=1)
        plt.title("PCA av numeriska hälsovariabler")
        plt.xlabel(f"PC1 ({var1:.1f}% förklarad varians)")
        plt.ylabel(f"PC2 ({var2:.1f}% förklarad varians)")
        plt.legend(title="Sjukdom (0/1)")
        plt.tight_layout()
        plt.show()