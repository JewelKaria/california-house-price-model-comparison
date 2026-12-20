"""Builds Task2_Report.pdf (1-2 pages) from outputs/results.json and figures. Run the notebook first."""
import json
from pathlib import Path
from PIL import Image as PI
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, ListFlowable, ListItem, KeepTogether

OUT = Path("outputs"); R = json.load(open(OUT / "results.json"))
req, fin, fe, fm = R["required_table"], R["final_table"], R["feature_engineering"], R["final_metrics"]
NAVY = colors.HexColor("#1a365d")
ss = getSampleStyleSheet()
base = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9, leading=12, spaceAfter=3)
h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=3, textColor=NAVY)
title = ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=NAVY, spaceAfter=1)
sub = ParagraphStyle("s", parent=base, fontSize=9.5, textColor=colors.HexColor("#4a5568"), spaceAfter=4)
cap = ParagraphStyle("c", parent=base, fontSize=7.8, leading=9.5, textColor=colors.HexColor("#4a5568"), alignment=1, spaceAfter=4)

def img(name, w):
    iw, ih = PI.open(OUT / name).size
    return Image(str(OUT / name), width=w * cm, height=w * cm * ih / iw)

def bullets(items):
    return ListFlowable([ListItem(Paragraph(i, base), leftIndent=11) for i in items], bulletType="bullet", start="•", leftIndent=11, bulletFontSize=7)

def table(data, widths, bold=()):
    t = Table(data, colWidths=[w * cm for w in widths])
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
          ("FONTSIZE", (0, 0), (-1, -1), 8), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf2f7")]),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")), ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    for r in bold: st.append(("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"))
    t.setStyle(TableStyle(st)); return t

base_lr = next(r for r in req if r["Model"] == "Linear Regression")
imp = lambda a, b: (1 - a / b) * 100
S = [Paragraph("Feature Engineering, Model Optimization &amp; Performance Comparison", title),
     Paragraph("AI &amp; ML Internship – Task 2 &nbsp;|&nbsp; California Housing dataset &nbsp;|&nbsp; Prepared by: Jewel Kariya", sub)]

S += [Paragraph("1. Objective", h1),
      Paragraph(f"Improve on the Task 1 baseline by preparing the data correctly, training several regression models, comparing them with objective metrics "
                f"(RMSE, MAE, R<super>2</super>) and selecting a final model with justification. Data: {R['n_rows']:,} California block groups, 8 input features, target = median house value "
                f"(units of $100,000). Split: {R['n_train']:,} train / {R['n_test']:,} test (80/20, random_state=42).", base)]

S += [Paragraph("2. Methodology", h1),
      bullets(["<b>Preprocessing:</b> median imputation and <b>StandardScaler</b> inside a scikit-learn Pipeline. The data is split <i>first</i> and the scaler is fitted on training data only, "
               "which avoids the data leakage that scaling before the split would cause.",
               "<b>Required models:</b> Linear Regression (baseline), Ridge (alpha = 1) and Decision Tree (max_depth = 5). "
               "Random Forest and Gradient Boosting were added as extras.",
               "<b>Evaluation:</b> RMSE, MAE and R<super>2</super> on the test set, 5-fold cross-validation on the training set, and the train-test gap as an overfitting check.",
               "<b>Optimization:</b> 8 engineered features (bedroom ratio, rooms per person, log population, distance to LA, SF, SD, San Jose and the nearest of them) "
               "followed by cross-validated grid search for each model. <b>Selection rule:</b> lowest cross-validated RMSE on training data; the test set is used once to report performance."])]

rows = [["Model (original 8 features)", "Train R2", "Test R2", "Test RMSE", "Test MAE", "CV RMSE"]]
for r in req: rows.append([r["Model"], f"{r['Train R2']:.3f}", f"{r['Test R2']:.3f}", f"{r['Test RMSE']:.3f}", f"{r['Test MAE']:.3f}", f"{r['CV RMSE']:.3f}"])
rows2 = [["Model (tuned, engineered features)", "Train R2", "Test R2", "Test RMSE", "Test MAE", "CV RMSE"]]
for r in fin: rows2.append([r["Model"], f"{r['Train R2']:.3f}", f"{r['Test R2']:.3f}", f"{r['Test RMSE']:.3f}", f"{r['Test MAE']:.3f}", f"{r['CV RMSE (train)']:.3f}"])
S += [Paragraph("3. Results – model performance comparison", h1),
      Paragraph("<b>Table 1 – the three required models</b> (RMSE/MAE in units of $100k; lower is better):", base),
      table(rows, [6, 2, 2, 2.2, 2.2, 2.2], bold=(1,)), Spacer(1, 5),
      Paragraph("<b>Table 2 – all models after feature engineering and tuning</b> (ranked by cross-validated RMSE):", base),
      table(rows2, [6, 2, 2, 2.2, 2.2, 2.2], bold=(1,)), Spacer(1, 4)]

S += [Table([[img("fig_overfitting.png", 8.6), img("fig_feature_engineering.png", 8.6)]], colWidths=[8.9 * cm, 8.9 * cm],
            style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]),
      Paragraph("Figure 1 – Overfitting: train vs. test R<super>2</super> by tree depth (left); effect of feature engineering on test R<super>2</super> (right).", cap),
      img("fig_final_model.png", 15.5), Paragraph(f"Figure 2 – Selected model ({R['best_model']}): actual vs. predicted prices and residuals on the test set.", cap)]

top = list(R["top_features"])
S += [Paragraph("4. Findings and conclusion", h1),
      bullets([f"<b>Required models:</b> the Decision Tree was best (R<super>2</super> {req[0]['Test R2']:.2f}) ahead of Linear and Ridge (R<super>2</super> {base_lr['Test R2']:.2f}). "
               "Ridge equalled Linear Regression because the models underfit, so regularisation had nothing to fix.",
               f"<b>Scaling</b> did not change these models' scores (trees and plain regression are scale-invariant) but remains correct practice and is needed for scale-sensitive models.",
               f"<b>Overfitting:</b> a depth-20 tree reached R<super>2</super> {R['overfit']['train_r2_depth20']:.3f} on training data but only {R['overfit']['test_r2_depth20']:.2f} on test data.",
               f"<b>Feature engineering</b> improved every model (Linear Regression RMSE {imp(fe[0]['Test RMSE (engineered)'], fe[0]['Test RMSE (original)']):.0f}% lower); location features mattered most.",
               f"<b>Final model: {R['best_model']}</b> – lowest CV RMSE ({fin[0]['CV RMSE (train)']:.3f}), confirmed on the test set: R<super>2</super> {fm['R2']:.3f}, RMSE {fm['RMSE']:.3f}, "
               f"MAE {fm['MAE']:.3f} (about ${fm['MAE']*1e5:,.0f}, versus ${base_lr['Test MAE']*1e5:,.0f} for the Task 1 baseline). Its train-test gap is moderate ({fin[0]['Overfit gap']:.2f}). "
               f"Most important features: {', '.join(top[:4])}.",
               "<b>Limitations:</b> less interpretable than Linear Regression; the target is capped at $500k and the data is from 1990. "
               "The model is saved with joblib (<font face='Courier'>outputs/best_model.joblib</font>) and accepts the 8 raw columns."])]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(1.6 * cm, 0.9 * cm, "AI & ML Internship – Task 2: Model Comparison"); c.drawRightString(A4[0] - 1.6 * cm, 0.9 * cm, f"Page {d.page}"); c.restoreState()
doc = SimpleDocTemplate("Task2_Report.pdf", pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.2 * cm, bottomMargin=1.5 * cm,
                        title="Task 2 – Model Comparison")
doc.build(S, onFirstPage=footer, onLaterPages=footer); print("Report written")
