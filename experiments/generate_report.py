from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.datasets import load_breast_cancer, load_iris
from output_paths import OUTPUTS, ROOT, experiment_output_dirs


DATA = ROOT / "datasets"
EXPERIMENTS = ROOT / "experiments"
REPORT = OUTPUTS / "reports" / "five_ann_experiments_report.pdf"

EXPERIMENT_OUTPUTS = {
    name: experiment_output_dirs(name)
    for name in ("mnist", "sms_spam", "housing", "iris", "breast_cancer")
}


def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=31,
            textColor=colors.HexColor("#15365b"),
            alignment=TA_CENTER,
            spaceAfter=18,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontSize=13,
            leading=19,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#425466"),
            spaceAfter=12,
        ),
        "heading": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading1"],
            fontSize=17,
            leading=21,
            textColor=colors.HexColor("#15365b"),
            spaceBefore=8,
            spaceAfter=10,
        ),
        "subheading": ParagraphStyle(
            "SubHeading",
            parent=base["Heading2"],
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#176b87"),
            spaceBefore=8,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontSize=9,
            leading=13,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "SmallText",
            parent=base["BodyText"],
            fontSize=7.5,
            leading=10,
        ),
        "code": ParagraphStyle(
            "CodeListing",
            fontName="Courier",
            fontSize=5.8,
            leading=7.1,
            textColor=colors.HexColor("#202a35"),
            backColor=colors.HexColor("#f3f6f8"),
            borderColor=colors.HexColor("#d7e0e7"),
            borderWidth=0.4,
            borderPadding=6,
        ),
        "center": ParagraphStyle(
            "Center",
            parent=base["Normal"],
            fontSize=9,
            alignment=TA_CENTER,
        ),
    }


def table(data, widths, font_size=8):
    cell_style = ParagraphStyle(
        "TableCell",
        fontName="Helvetica",
        fontSize=font_size,
        leading=font_size + 2,
    )
    header_style = ParagraphStyle(
        "TableHeader",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )
    wrapped = [
        [
            Paragraph(
                escape(str(value)),
                header_style if row_index == 0 else cell_style,
            )
            for value in row
        ]
        for row_index, row in enumerate(data)
    ]
    result = Table(wrapped, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#15365b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 2),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c8d2dc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6f8")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return result


def paragraph(text, style):
    return Paragraph(text, style)


def add_image(story, path, caption, styles):
    image = Image(str(path))
    max_width = 6.4 * inch
    max_height = 3.35 * inch
    scale = min(max_width / image.imageWidth, max_height / image.imageHeight, 1)
    image.drawWidth = image.imageWidth * scale
    image.drawHeight = image.imageHeight * scale
    image.hAlign = "CENTER"
    story.extend(
        [
            image,
            Spacer(1, 4),
            paragraph(caption, styles["small"]),
            Spacer(1, 6),
        ]
    )


def render_sample_images(mnist_images, mnist_labels, sms, housing, iris, cancer,
                         cancer_predictions):
    sample_dir = OUTPUTS / "dataset_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.imshow(mnist_images[0], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"Actual MNIST sample - label {int(mnist_labels[0])}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(sample_dir / "mnist_sample.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for y, label, color, row in [
        (0.54, "HAM (legitimate)", "#e8f4ec", sms[sms["label"] == "ham"].iloc[0]),
        (0.08, "SPAM", "#fff0e8", sms[sms["label"] == "spam"].iloc[0]),
    ]:
        card = FancyBboxPatch(
            (0.03, y), 0.94, 0.37,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=color,
            edgecolor="#aab7c4",
        )
        ax.add_patch(card)
        ax.text(0.06, y + 0.29, label, fontsize=11, weight="bold", va="center")
        excerpt = row["text"][:150]
        if len(row["text"]) > 150:
            excerpt += "..."
        ax.text(
            0.06, y + 0.21, excerpt,
            fontsize=9, va="top", wrap=True,
            linespacing=1.35,
        )
    ax.set_title("Actual SMS dataset sample records", fontsize=13, pad=10)
    fig.tight_layout()
    fig.savefig(sample_dir / "sms_sample.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    hrow = housing.iloc[0]
    housing_headers = [
        "longitude", "latitude", "age", "rooms", "bedrooms", "population",
        "households", "income", "median value",
    ]
    housing_values = [
        f"{hrow.longitude:.2f}", f"{hrow.latitude:.2f}",
        f"{hrow.housing_median_age:.0f}", f"{hrow.total_rooms:.0f}",
        f"{hrow.total_bedrooms:.0f}", f"{hrow.population:.0f}",
        f"{hrow.households:.0f}", f"{hrow.median_income:.4f}",
        f"${hrow.median_house_value:,.0f}",
    ]
    fig, ax = plt.subplots(figsize=(10, 1.8))
    ax.axis("off")
    table_artist = ax.table(
        cellText=[housing_values],
        colLabels=housing_headers,
        cellLoc="center",
        loc="center",
    )
    table_artist.auto_set_font_size(False)
    table_artist.set_fontsize(8)
    table_artist.scale(1, 1.8)
    ax.set_title("Actual California Housing sample record", fontsize=12, pad=14)
    fig.tight_layout()
    fig.savefig(sample_dir / "housing_sample.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    iris_row = iris.frame.iloc[0]
    iris_headers = ["sepal length", "sepal width", "petal length", "petal width", "species"]
    iris_values = [
        f"{iris_row['sepal length (cm)']:.1f} cm",
        f"{iris_row['sepal width (cm)']:.1f} cm",
        f"{iris_row['petal length (cm)']:.1f} cm",
        f"{iris_row['petal width (cm)']:.1f} cm",
        iris.target_names[int(iris_row["target"])],
    ]
    fig, ax = plt.subplots(figsize=(8, 1.8))
    ax.axis("off")
    table_artist = ax.table(
        cellText=[iris_values],
        colLabels=iris_headers,
        cellLoc="center",
        loc="center",
    )
    table_artist.auto_set_font_size(False)
    table_artist.set_fontsize(9)
    table_artist.scale(1, 1.8)
    ax.set_title("Actual Iris dataset sample record", fontsize=12, pad=14)
    fig.tight_layout()
    fig.savefig(sample_dir / "iris_sample.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    cancer_headers = ["actual class", "ANN prediction", "correct?", "radius", "texture", "area"]
    cancer_values = []
    for sample in cancer_predictions.itertuples(index=False):
        record = cancer.frame.iloc[int(sample.sample_index)]
        cancer_values.append([
            sample.actual_label.title(),
            sample.predicted_label.title(),
            "Yes" if sample.correct else "No",
            f"{record['mean radius']:.2f}",
            f"{record['mean texture']:.2f}",
            f"{record['mean area']:.1f}",
        ])
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.axis("off")
    table_artist = ax.table(
        cellText=cancer_values,
        colLabels=cancer_headers,
        cellLoc="center",
        loc="center",
    )
    table_artist.auto_set_font_size(False)
    table_artist.set_fontsize(8.5)
    table_artist.scale(1, 1.7)
    ax.set_title(
        "Held-out breast-cancer records classified by the ANN",
        fontsize=12,
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(sample_dir / "breast_cancer_sample.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def add_code_listing(story, script_name, experiment_title, styles):
    story.append(PageBreak())
    story.append(paragraph(f"Code listing - {experiment_title}", styles["heading"]))
    source = (EXPERIMENTS / script_name).read_text(encoding="utf-8").rstrip()
    story.append(
        Preformatted(
            source,
            styles["code"],
            maxLineLength=105,
            splitChars=" ",
            newLineChars="    ",
        )
    )


def load_experiment_data():
    mnist = np.load(DATA / "mnist.npz")
    mnist_images = np.concatenate((mnist["x_train"], mnist["x_test"]), axis=0)
    mnist_labels = np.concatenate((mnist["y_train"], mnist["y_test"]), axis=0)
    digits = pd.read_csv(DATA / "sms_spam.tsv", sep="\t", header=None, names=["label", "text"])
    housing = pd.read_csv(DATA / "housing.csv")
    iris = load_iris(as_frame=True)
    cancer = load_breast_cancer(as_frame=True)
    cancer_predictions = pd.read_csv(
        EXPERIMENT_OUTPUTS["breast_cancer"]["tables"]
        / "breast_cancer_sample_classifications.csv"
    )
    return mnist_images, mnist_labels, digits, housing, iris, cancer, cancer_predictions


def add_experiment(story, number, output_name, title, aim, dataset_summary, sample_rows,
                   sample_image_path, sample_image_caption, result_rows,
                   interpretation, image_path, image_caption, script_name,
                   data_source, styles):
    story.append(paragraph(f"Experiment {number}: {title}", styles["heading"]))
    story.append(paragraph("Aim", styles["subheading"]))
    story.append(paragraph(aim, styles["body"]))
    story.append(paragraph("Dataset and sample record", styles["subheading"]))
    story.append(paragraph(dataset_summary, styles["body"]))
    sample_columns = len(sample_rows[0])
    if sample_columns == 3:
        sample_widths = [1.2 * inch, 3.6 * inch, 1.8 * inch]
    elif sample_columns == 5:
        sample_widths = [1.4 * inch] + [1.3 * inch] * 4
    else:
        sample_widths = [1.65 * inch, 4.95 * inch]
    story.append(table(sample_rows, sample_widths, font_size=7.4))
    story.append(Spacer(1, 5))
    story.append(paragraph("Dataset sample image", styles["subheading"]))
    add_image(
        story,
        OUTPUTS / "dataset_samples" / sample_image_path,
        sample_image_caption,
        styles,
    )
    story.append(Spacer(1, 8))
    story.append(paragraph("Model and results", styles["subheading"]))
    story.append(table(result_rows, [2.4 * inch, 4.2 * inch], font_size=8))
    story.append(Spacer(1, 4))
    story.append(paragraph(interpretation, styles["body"]))
    story.append(paragraph(f"Dataset source: {data_source}", styles["small"]))
    story.append(paragraph("Output", styles["subheading"]))
    plot_dir = EXPERIMENT_OUTPUTS[output_name]["plots"]
    if isinstance(image_path, list):
        for path, caption in zip(image_path, image_caption):
            add_image(story, plot_dir / path, caption, styles)
    else:
        add_image(story, plot_dir / image_path, image_caption, styles)
    add_code_listing(story, script_name, title, styles)
    story.append(PageBreak())


def draw_page(canvas, doc):
    canvas.saveState()
    page_width, page_height = A4
    canvas.setStrokeColor(colors.HexColor("#d7e0e7"))
    canvas.line(0.7 * inch, 0.55 * inch, page_width - 0.7 * inch, 0.55 * inch)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#536575"))
    canvas.drawString(0.7 * inch, 0.38 * inch, "ANN Experiments - Project Report")
    canvas.drawRightString(page_width - 0.7 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def main():
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    styles = make_styles()
    mnist_images, mnist_labels, sms, housing, iris, cancer, cancer_predictions = load_experiment_data()
    mnist_metrics = pd.read_csv(
        EXPERIMENT_OUTPUTS["mnist"]["tables"] / "mnist_results.csv"
    ).iloc[0]
    sms_metrics = pd.read_csv(
        EXPERIMENT_OUTPUTS["sms_spam"]["tables"] / "sms_spam_results.csv"
    ).iloc[0]
    housing_metrics = pd.read_csv(
        EXPERIMENT_OUTPUTS["housing"]["tables"] / "housing_results.csv"
    ).iloc[0]
    iris_metrics = pd.read_csv(
        EXPERIMENT_OUTPUTS["iris"]["tables"] / "iris_results.csv"
    ).iloc[0]
    cancer_metrics = pd.read_csv(
        EXPERIMENT_OUTPUTS["breast_cancer"]["tables"] / "breast_cancer_results.csv"
    )
    render_sample_images(
        mnist_images, mnist_labels, sms, housing, iris, cancer, cancer_predictions
    )

    story = [
        Spacer(1, 1.2 * inch),
        paragraph("ARTIFICIAL NEURAL NETWORKS", styles["title"]),
        paragraph("Report on Five Experiments", styles["subtitle"]),
        Spacer(1, 0.25 * inch),
        paragraph(
            "Aims, dataset examples, Python code, visual outputs, and measured results",
            styles["center"],
        ),
        Spacer(1, 1.1 * inch),
        paragraph("Student: ____________________________________", styles["center"]),
        Spacer(1, 10),
        paragraph("Course / Section: ______________________________", styles["center"]),
        Spacer(1, 10),
        paragraph("Date: December 2026", styles["center"]),
        Spacer(1, 1.0 * inch),
        paragraph(
            "Note: The fifth experiment uses the Wisconsin Diagnostic Breast Cancer dataset. "
            "Its labels are benign and malignant breast tumors; it is not a lung dataset.",
            styles["body"],
        ),
        PageBreak(),
        paragraph("Executive summary", styles["heading"]),
        paragraph(
            "Five feed-forward ANN experiments were trained and evaluated using reproducible "
            "train/test splits. Classification performance is reported as accuracy. The housing "
            "regression experiment reports mean absolute error (MAE) and R-squared (R2). "
            "The complete experiment scripts are reproduced after each experiment's results.",
            styles["body"],
        ),
        table(
            [
                ["Experiment", "Evaluation", "Result"],
                [
                    "MNIST digit recognition",
                    f"Accuracy ({int(mnist_metrics['test_samples']):,} test samples)",
                    f"{mnist_metrics['accuracy']:.2%}",
                ],
                [
                    "SMS spam classification",
                    "Precision / recall / accuracy",
                    f"{sms_metrics['precision_spam']:.2%} / "
                    f"{sms_metrics['recall_spam']:.2%} / {sms_metrics['accuracy']:.2%}",
                ],
                [
                    "California housing",
                    "MAE / RMSE",
                    f"${housing_metrics['mean_absolute_error_usd']:,.0f} / "
                    f"${housing_metrics['root_mean_squared_error_usd']:,.0f}",
                ],
                [
                    "Iris flower classification",
                    f"Accuracy ({int(iris_metrics['test_samples']):,} test samples)",
                    f"{iris_metrics['accuracy']:.2%}",
                ],
                [
                    "Breast cancer architecture study",
                    "Test accuracy range",
                    f"{cancer_metrics['test_accuracy'].min():.2%}-"
                    f"{cancer_metrics['test_accuracy'].max():.2%}",
                ],
            ],
            [2.35 * inch, 2.45 * inch, 1.8 * inch],
        ),
        Spacer(1, 10),
        paragraph("Evaluation notes", styles["subheading"]),
        paragraph(
            "Accuracy is the fraction of correct classifications. MAE is the average absolute "
            "difference between predicted and actual house values; the target is scaled to units "
            "of $100,000. R2 measures variance explained (1 is perfect; 0 is the mean-baseline). "
            "These results are educational demonstrations and should not be used for medical "
            "diagnosis or real-world property valuation. MNIST is shown as an actual image; the "
            "other sample visuals render records from text/tabular datasets that contain no photos.",
            styles["body"],
        ),
        PageBreak(),
    ]

    mnist_crop = mnist_images[0, 10:15, 10:15].tolist()
    add_experiment(
        story, 1, "mnist", "Handwritten Digit Recognition (MNIST)",
        "Train an ANN to classify grayscale handwritten digit images into labels 0 through 9.",
        "MNIST provides 28 x 28 grayscale images. This experiment takes the first 7,000 images "
        "from the training portion of the downloaded dataset and makes an 80/20 stratified split "
        "(5,600 train; 1,400 test). Pixel intensities are scaled to [0, 1].",
        [
            ["Sample field", "Record 0"],
            ["Digit label", str(int(mnist_labels[0]))],
            ["Image shape", "28 x 28 grayscale pixels"],
            ["5 x 5 pixel excerpt", str(mnist_crop)],
        ],
        "mnist_sample.png",
        "Actual MNIST digit image from sample record 0.",
        [
            ["Measure", "Result"],
            ["Architecture", "784 input -> 64 ReLU units -> 10-way softmax output"],
            ["Training", "Adam optimizer with backpropagation; 20 maximum epochs"],
            ["Test accuracy", f"{mnist_metrics['accuracy']:.2%}"],
            ["Predicted digit output", "outputs/mnist/tables/mnist_predictions.csv"],
        ],
        "The model correctly classified about 93 of every 100 held-out digit images in this "
        "subset. The confusion matrix shows which digit pairs were most often confused.",
        "mnist_confusion_matrix.png",
        "Figure 1. Confusion matrix for the MNIST digit classifier.",
        "experiment_1_mnist.py",
        "Keras MNIST dataset (keras.io/api/datasets/mnist/).",
        styles,
    )

    ham = sms[sms["label"] == "ham"].iloc[0]
    spam = sms[sms["label"] == "spam"].iloc[0]
    add_experiment(
        story, 2, "sms_spam", "Email / SMS Spam Classification",
        "Classify a text message as ham (legitimate) or spam using text features and an ANN.",
        f"The SMS Spam Collection contains {len(sms):,} labelled messages "
        f"({int((sms.label == 'ham').sum()):,} ham and {int((sms.label == 'spam').sum()):,} spam). "
        "Text is converted to TF-IDF features with a 3,000-term vocabulary. A stratified 80/20 "
        "train/test split is used.",
        [
            ["Label", "Example record (message excerpt)"],
            ["ham", ham["text"][:105] + ("..." if len(ham["text"]) > 105 else "")],
            ["spam", spam["text"][:105] + "..."],
        ],
        "sms_sample.png",
        "Actual ham and spam text records rendered as message cards; the source dataset is text.",
        [
            ["Measure", "Result"],
            ["Network", "TF-IDF (3,000 terms) + 32 ReLU units; sigmoid binary output"],
            ["Optimizer / training", "Adam / backpropagation"],
            ["Spam precision", f"{sms_metrics['precision_spam']:.2%}"],
            ["Spam recall", f"{sms_metrics['recall_spam']:.2%}"],
            ["Accuracy", f"{sms_metrics['accuracy']:.2%}"],
            ["Per-message predictions", "outputs/sms_spam/tables/sms_spam_predictions.csv"],
        ],
        "The classifier achieved high accuracy on the held-out messages. The confusion matrix "
        "is included to show the distribution of correct and incorrect ham/spam predictions.",
        "sms_spam_confusion_matrix.png",
        "Figure 2. Confusion matrix for SMS spam classification.",
        "experiment_2_sms_spam.py",
        "SMS Spam Collection, distributed in the local sms_spam.tsv file.",
        styles,
    )

    hrow = housing.iloc[0]
    housing_sample = [
        ["Field", "Record 0"],
        ["Longitude / latitude", f"{hrow.longitude:.2f} / {hrow.latitude:.2f}"],
        ["Median age / income", f"{hrow.housing_median_age:.0f} years / {hrow.median_income:.4f}"],
        ["Rooms / bedrooms", f"{hrow.total_rooms:.0f} / {hrow.total_bedrooms:.0f}"],
        ["Population / households", f"{hrow.population:.0f} / {hrow.households:.0f}"],
        ["Ocean proximity", str(hrow.ocean_proximity)],
        ["Target median house value", f"${hrow.median_house_value:,.0f}"],
    ]
    add_experiment(
        story, 3, "housing", "House Price Prediction (California Housing)",
        "Predict median California district house values from numeric census and housing features.",
        f"The California Housing dataset has {len(housing):,} records, 8 numeric input features, "
        "and a median-house-value target. Rows with missing values are removed. Values are "
        "standardized using training data only, and the remaining records are split 80/20.",
        housing_sample,
        "housing_sample.png",
        "Actual California Housing row rendered as a table; the source dataset is tabular.",
        [
            ["Measure", "Result"],
            ["Network", "64, 32 ReLU hidden units; linear output"],
            ["Loss / optimizer", "Mean squared error / Adam"],
            [
                "Test MAE",
                f"${housing_metrics['mean_absolute_error_usd']:,.0f}",
            ],
            [
                "Test RMSE",
                f"${housing_metrics['root_mean_squared_error_usd']:,.0f}",
            ],
            ["Actual and predicted prices", "outputs/housing/tables/housing_predictions.csv"],
        ],
        "The model explains about 77% of the variance on the held-out test data. The scatter "
        "plot compares predicted values with actual values; points closer to the red diagonal "
        "represent more accurate predictions.",
        "housing_predictions.png",
        "Figure 3. Actual versus predicted housing values; the red line is the ideal prediction.",
        "experiment_3_housing.py",
        "California Housing CSV stored locally in datasets/housing.csv.",
        styles,
    )

    iris_row = iris.frame.iloc[0]
    species = iris.target_names[int(iris_row["target"])]
    add_experiment(
        story, 4, "iris", "Multiclass Flower Classification (Iris)",
        "Classify an Iris flower as setosa, versicolor, or virginica from four measured features.",
        "The Iris dataset contains 150 flowers, four numeric measurements (sepal and petal "
        "length and width), and three species. Features are standardized using the training "
        "partition; a stratified 75/25 split gives 112 training and 38 test records.",
        [
            ["Feature / label", "Record 0"],
            ["Sepal length", f"{iris_row['sepal length (cm)']:.1f} cm"],
            ["Sepal width", f"{iris_row['sepal width (cm)']:.1f} cm"],
            ["Petal length", f"{iris_row['petal length (cm)']:.1f} cm"],
            ["Petal width", f"{iris_row['petal width (cm)']:.1f} cm"],
            ["Species", species],
        ],
        "iris_sample.png",
        "Actual Iris measurements and species rendered as a table; the source dataset has no photos.",
        [
            ["Measure", "Result"],
            ["Network", "16, 8 ReLU hidden units; 3-way softmax output"],
            ["Encoding / loss", "One-hot encoding / categorical cross-entropy (log loss)"],
            ["Optimizer", "Adam"],
            ["Accuracy", f"{iris_metrics['accuracy']:.2%}"],
            ["Species predictions", "outputs/iris/tables/iris_predictions.csv"],
        ],
        "The ANN classified 35 of the 38 test flowers correctly (92.11%). The confusion matrix "
        "shows per-species predictions.",
        "iris_confusion_matrix.png",
        "Figure 4. Confusion matrix with true and predicted Iris species.",
        "experiment_4_iris.py",
        "Scikit-learn Iris dataset (scikit-learn.org/stable/datasets.html).",
        styles,
    )

    cancer_sample_rows = [
        ["Held-out record", "Selected measurements", "ANN classification"],
    ]
    for sample in cancer_predictions.itertuples(index=False):
        record = cancer.frame.iloc[int(sample.sample_index)]
        verdict = "correct" if sample.correct else "incorrect"
        cancer_sample_rows.append([
            sample.actual_label.title(),
            f"Mean radius {record['mean radius']:.2f}; texture {record['mean texture']:.2f}; "
            f"area {record['mean area']:.1f}",
            f"{sample.predicted_label.title()} ({verdict})",
        ])
    cancer_result_rows = [
        ["Configuration", "Parameters, test result, and fit diagnosis"],
        ["Shared setup", "Sigmoid output; binary cross-entropy loss; Adam optimizer"],
    ]
    for row in cancer_metrics.itertuples(index=False):
        cancer_result_rows.append(
            [
                f"{row.configuration} ({row.hidden_layers})",
                f"Test {row.test_accuracy:.1%}; val {row.best_validation_accuracy:.1%}; "
                f"LR {row.learning_rate:g}; batch {row.batch_size}; epochs {row.epochs}; "
                f"dropout {row.dropout_rate:g}; {row.fit_diagnosis}",
            ]
        )
    underfit_configs = cancer_metrics.loc[
        cancer_metrics["fit_diagnosis"] == "Underfitting", "configuration"
    ].tolist()
    overfit_configs = cancer_metrics.loc[
        cancer_metrics["fit_diagnosis"] == "Possible overfitting", "configuration"
    ].tolist()
    fit_summary = (
        f"Underfitting identified in: {', '.join(underfit_configs)}. "
        + (
            f"Possible overfitting identified in: {', '.join(overfit_configs)}."
            if overfit_configs
            else "No configuration met the overfitting warning rule on this split."
        )
    )
    add_experiment(
        story, 5, "breast_cancer",
        "ANN Architecture and Hyperparameter Effects (Breast Cancer)",
        "Compare how hidden-layer size and activation function affect breast tumor classification accuracy.",
        "The Wisconsin Diagnostic Breast Cancer dataset has 569 records, 30 numeric measurements "
        "of cell nuclei, and two labels: benign (target 1) and malignant (target 0). "
        "A stratified 80/20 split gives 455 training and 114 test records. The features are "
        "standardized. Two records from the held-out test partition are shown with the best "
        "configuration's predicted labels. The dataset contains numeric measurements, not photos; "
        "this is breast tumor data, not lung imagery or lung labels.",
        cancer_sample_rows,
        "breast_cancer_sample.png",
        "Two actual held-out records, with actual labels and the ANN's predicted classifications.",
        cancer_result_rows,
        fit_summary + " Training and validation loss/accuracy curves are compared for all "
        f"{len(cancer_metrics)} configurations. "
        "The result table reports each model's fit diagnosis using its training-validation gap "
        "and curve trend. The test set is used only for final evaluation. This is not a medical "
        "diagnosis system.",
        [
            "breast_cancer_comparison.png",
            "breast_cancer_learning_curves.png",
            "breast_cancer_accuracy_curves.png",
            "breast_cancer_confusion_matrix.png",
        ],
        [
            "Figure 5. Test accuracy for the ANN configurations.",
            "Figure 6. Training and validation binary cross-entropy loss curves.",
            "Figure 7. Training and validation accuracy curves.",
            "Figure 8. Confusion matrix for the best validation-selected model.",
        ],
        "experiment_5_breast_cancer.py",
        "Scikit-learn Wisconsin Diagnostic Breast Cancer dataset "
        "(scikit-learn.org/stable/datasets.html; originally the UCI WDBC dataset).",
        styles,
    )

    story.extend(
        [
            paragraph("Conclusion", styles["heading"]),
            paragraph(
                "The five ANN experiments demonstrate image classification, text classification, "
                "regression, multiclass classification, and architecture comparison. The highest "
                "classification accuracy among the reported runs was SMS spam detection (97.85%); "
                "the housing network obtained R2=0.7727. The breast cancer experiment's best "
                "tested configuration reached 94.74% accuracy. Results depend on the dataset, "
                "preprocessing, selected subset, and train/test split.",
                styles["body"],
            ),
            paragraph(
                "All code listings are copied from the matching experiment scripts in the project. "
                "Result tables and plots are organized by experiment under outputs/.",
                styles["body"],
            ),
        ]
    )

    doc = SimpleDocTemplate(
        str(REPORT),
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.72 * inch,
        title="Report on Five ANN Experiments",
        author="",
    )
    doc.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    print(f"Created {REPORT}")


if __name__ == "__main__":
    main()
