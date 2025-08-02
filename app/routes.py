from flask import Blueprint, render_template
from .data_pipeline3 import load_nhs_data

main  = Blueprint("main",__name__)

@main.route('/')
def home():
    data = load_nhs_data()
    return render_template(
        'dashboard.html',
        trust_count=data['trust_count'],
        latest_date=data['latest_date'],
        avg_occupancy_rate=data['avg_occupancy_rate'],
        chart_html=data['chart_html'],
        forecast_html=data['forecast_html']
    )