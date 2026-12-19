"""Capture real screenshots of the running app (needs: pip install playwright; python -m playwright install chromium)."""
import subprocess,sys,time
from playwright.sync_api import sync_playwright
srv=subprocess.Popen([sys.executable,"-m","streamlit","run","app.py","--server.headless","true","--server.port","8766"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    time.sleep(10)
    with sync_playwright() as p:
        b=p.chromium.launch();pg=b.new_page(viewport={"width":1500,"height":1300});pg.goto("http://localhost:8766");pg.wait_for_selector("text=Dashboard",timeout=30000);time.sleep(4)
        shot=lambda n:(time.sleep(4),pg.screenshot(path=f"reports/screenshots/{n}.png"))
        go=lambda t:pg.locator("label",has_text=t).first.click()
        shot("1_dashboard");go("Risk Prediction");pg.wait_for_selector("text=Assess risk");shot("2_booking_form")
        pg.get_by_role("button",name="Assess risk").click();pg.wait_for_selector("text=Risk band");shot("3_prediction_result")
        go("Explainability");pg.wait_for_selector("text=Last assessed booking");time.sleep(3);shot("4_explainability")
        go("Model Performance");pg.wait_for_selector("text=Threshold trade-offs");shot("5_model_performance")
        go("Dataset");pg.wait_for_selector("text=Dataset: Hotel Booking Demand");shot("6_dataset_insights");b.close()
finally: srv.terminate()
