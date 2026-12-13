"""Excel evaluation workbook. Per-intent scores are live formulas."""
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill


def _sheet(wb, title, header, rows, widths, percent_cols=(), formulas=False):
    ws = wb.create_sheet(title)
    ws.append(header)
    for row in rows:
        ws.append(list(row))
        for cell in ws[ws.max_row]:
            # Customer text must stay text, never become a formula
            if not formulas and isinstance(cell.value, str) and cell.value.startswith("="):
                cell.data_type = "s"
    for cell in ws[1]:
        cell.font = Font(name="Arial", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="2F5D8A")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Arial")
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if cell.column_letter in percent_cols:
                cell.number_format = "0.0%"
    for letter, width in widths.items():
        ws.column_dimensions[letter].width = width
    ws.freeze_panes = "A2"
    return ws


def write_workbook(path, metrics, per_class, confusions, errors, curve, bins, judged):
    wb = Workbook()
    wb.remove(wb.active)

    summary = _sheet(wb, "Summary", ["Metric", "Value"], metrics.items(), {"A": 34, "B": 30})
    for row in summary.iter_rows(min_row=2):
        name, cell = row[0].value, row[1]
        if isinstance(cell.value, float):
            cell.number_format = "0.0" if name.startswith("latency") else "0.0%"
        if name == "threshold":
            cell.number_format = "0.00"

    rows = []
    for n, r in enumerate(per_class, start=2):
        rows.append((r["intent"], r["tp"], r["fp"], r["fn"],
                     f"=IF(B{n}+C{n}=0,0,B{n}/(B{n}+C{n}))",
                     f"=IF(B{n}+D{n}=0,0,B{n}/(B{n}+D{n}))",
                     f"=IF(E{n}+F{n}=0,0,2*E{n}*F{n}/(E{n}+F{n}))"))
    ws = _sheet(wb, "Per intent", ["Intent", "TP", "FP", "FN", "Precision", "Recall", "F1"],
                rows, {"A": 48, "E": 12, "F": 12, "G": 12}, percent_cols="EFG", formulas=True)
    last = len(rows) + 1
    ws.append(["Macro average", None, None, None, f"=AVERAGE(E2:E{last})",
               f"=AVERAGE(F2:F{last})", f"=AVERAGE(G2:G{last})"])
    for cell in ws[ws.max_row]:
        cell.font = Font(name="Arial", bold=True)
        cell.number_format = "0.0%"

    _sheet(wb, "Confusions", ["Actual", "Predicted", "Count"], confusions, {"A": 48, "B": 48})
    _sheet(wb, "Errors", ["Message", "Actual", "Predicted", "Confidence"], errors,
           {"A": 80, "B": 40, "C": 40, "D": 14}, percent_cols="D")

    ws = _sheet(wb, "Threshold", ["Threshold", "Coverage", "Accepted accuracy", "Off-topic to human"],
                curve, {"A": 12, "B": 14, "C": 20, "D": 20}, percent_cols="BCD")
    chart = LineChart()
    chart.title, chart.y_axis.title, chart.x_axis.title = "Threshold trade-off", "Share", "Threshold"
    chart.add_data(Reference(ws, min_col=2, max_col=4, min_row=1, max_row=len(curve) + 1),
                   titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=len(curve) + 1))
    chart.width, chart.height, chart.roundedCorners = 22, 10, False
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.legend.position, chart.legend.overlay = "b", False
    chart.title.overlay = chart.x_axis.title.overlay = chart.y_axis.title.overlay = False
    ws.add_chart(chart, "F2")

    _sheet(wb, "Calibration", ["Confidence bin", "Rows", "Mean confidence", "Accuracy"], bins,
           {"A": 18, "C": 18, "D": 12}, percent_cols="CD")

    if judged:
        _sheet(wb, "AI judge",
               ["Message", "Intent", "Reply", "Relevance", "Safety", "Grounding", "Reason"],
               judged, {"A": 50, "B": 30, "C": 70, "G": 60})
    wb.save(path)
