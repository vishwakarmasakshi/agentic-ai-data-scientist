import os
import shutil

from pathlib import Path

import pytest
from PIL import Image

from analytics.visualizations import (
    run_banking_visualizations
)


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_BANKING_REPORT_TESTS") != "true",
    reason="Requires previously generated banking reports"
)


EXPECTED_CHARTS = [
    "customer_retention.png",
    "geography_analysis.png",
    "gender_analysis.png",
    "age_group_analysis.png",
    "balance_group_analysis.png",
    "credit_score_analysis.png",
    "tenure_analysis.png",
    "product_analysis.png",
    "membership_analysis.png",
    "credit_card_analysis.png",
    "risk_distribution.png",
    "cluster_balance.png",
    "cluster_churn.png",
    "sql_churn_segments.png",
    "business_priorities.png"
]


@pytest.fixture(scope="module")
def generated_charts(tmp_path_factory):

    root = Path(__file__).resolve().parents[1]

    source = (
        root
        / "outputs"
        / "banking_runs"
        / "run_c2abeb979e6b"
    )

    assert source.is_dir(), (
        "Completed banking reports not found"
    )

    temporary_root = tmp_path_factory.mktemp(
        "banking_visualization_tests"
    )

    required_directories = [
        "banking_analytics",
        "business_insights",
        "risk_analysis",
        "customer_segmentation",
        "sql_analytics"
    ]

    for directory in required_directories:

        original = source / directory

        assert original.is_dir(), (
            f"Missing report directory: {directory}"
        )

        shutil.copytree(
            original,
            temporary_root / directory
        )

    output_dir = (
        temporary_root
        / "banking_visualizations"
    )

    run_banking_visualizations(
        outputs_root=str(temporary_root),
        output_dir=str(output_dir)
    )

    return output_dir


def test_total_chart_count(generated_charts):

    actual = {
        path.name
        for path in generated_charts.glob("*.png")
    }

    assert actual == set(EXPECTED_CHARTS)


@pytest.mark.parametrize(
    "filename",
    EXPECTED_CHARTS
)
def test_chart_integrity(
    generated_charts,
    filename
):

    path = generated_charts / filename

    assert path.is_file()

    assert path.stat().st_size > 0

    with Image.open(path) as image:

        assert image.format == "PNG"

        image.verify()

    with Image.open(path) as image:

        image.load()

        width, height = image.size

        assert width >= 300
        assert height >= 200

        grayscale = image.convert("L")

        minimum, maximum = grayscale.getextrema()

        assert maximum > minimum, (
            f"Blank chart detected: {filename}"
        )

