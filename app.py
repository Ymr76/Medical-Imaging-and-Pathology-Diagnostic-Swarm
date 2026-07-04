import sys
import os
import markdown
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, 
    QLabel, QTextBrowser, QMessageBox, QFrame, QHBoxLayout
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QPixmap, QDragEnterEvent, QDropEvent
import qdarktheme

from main import run_medical_analysis


class AnalysisWorker(QThread):
    """Background thread to run the AI analysis without freezing the GUI."""
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path

    def run(self):
        try:
            # Run the CrewAI swarm
            report_md = run_medical_analysis(self.image_path)
            self.finished.emit(report_md)
        except Exception as e:
            self.error.emit(str(e))


class DropZone(QLabel):
    """Custom QLabel that accepts drag-and-drop file inputs."""
    file_dropped = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText("\n\n📥 Drag & Drop CT Scan Here\n(.png, .jpg)\n\n")
        self.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #4a90e2;
                border-radius: 10px;
                background-color: #1e1e2e;
                color: #a6accd;
            }
            QLabel:hover {
                border: 2px dashed #64ffda;
                background-color: #282a36;
            }
        """)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].isLocalFile():
                file_path = urls[0].toLocalFile().lower()
                if file_path.endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    event.acceptProposedAction()
                    self.setStyleSheet("""
                        QLabel {
                            border: 2px solid #64ffda;
                            border-radius: 10px;
                            background-color: #282a36;
                            color: #64ffda;
                        }
                    """)
                    return
        event.ignore()

    def dragLeaveEvent(self, event):
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #4a90e2;
                border-radius: 10px;
                background-color: #1e1e2e;
                color: #a6accd;
            }
        """)

    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #4a90e2;
                border-radius: 10px;
                background-color: #1e1e2e;
                color: #a6accd;
            }
        """)
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            self.file_dropped.emit(file_path)


class MedicalAIWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Medical AI Command Center")
        self.resize(1000, 800)
        self.setup_ui()

    def setup_ui(self):
        # Central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        # Title Label
        title_label = QLabel("🏥 Multi-Agent Medical CT Scan Analysis")
        title_label.setFont(QFont("Arial", 22, QFont.Weight.Bold))
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)

        # Subtitle
        subtitle = QLabel("Powered by Swin Transformer & CrewAI Swarm")
        subtitle.setFont(QFont("Arial", 12))
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("color: #8892b0;")
        layout.addWidget(subtitle)

        # Horizontal split for Drop Zone and Image Preview
        top_layout = QHBoxLayout()
        layout.addLayout(top_layout)

        # Drop Zone
        self.drop_zone = DropZone()
        self.drop_zone.file_dropped.connect(self.process_scan)
        top_layout.addWidget(self.drop_zone, stretch=2)

        # Image Preview
        self.image_preview = QLabel("No Image Selected")
        self.image_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_preview.setMinimumSize(224, 224)
        self.image_preview.setMaximumSize(300, 300)
        self.image_preview.setStyleSheet("""
            QLabel {
                border: 1px solid #3b4252;
                border-radius: 5px;
                background-color: #0f111a;
            }
        """)
        top_layout.addWidget(self.image_preview, stretch=1)

        # Status Label
        self.status_label = QLabel("Status: Ready. Please drop a scan image above.")
        self.status_label.setFont(QFont("Arial", 11, QFont.Weight.Bold))
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("color: #64ffda;")
        layout.addWidget(self.status_label)

        # Markdown Report Viewer
        self.report_viewer = QTextBrowser()
        self.report_viewer.setOpenExternalLinks(True)
        self.report_viewer.setStyleSheet("""
            QTextBrowser {
                background-color: #1a1b26;
                color: #a9b1d6;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 14px;
                border-radius: 8px;
                padding: 15px;
                border: 1px solid #3b4252;
            }
        """)
        layout.addWidget(self.report_viewer)

    def process_scan(self, file_path):
        """Triggered when a file is dropped."""
        # 1. Update Preview
        pixmap = QPixmap(file_path)
        if not pixmap.isNull():
            # Scale to fit while maintaining aspect ratio
            scaled_pixmap = pixmap.scaled(
                self.image_preview.size(), 
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.image_preview.setPixmap(scaled_pixmap)
        
        # 2. Update UI State
        self.status_label.setText("Status: 🤖 AI Swarm is analyzing the scan... Please wait.")
        self.status_label.setStyleSheet("color: #ffb86c;")
        self.drop_zone.setText(f"\n\nProcessing:\n{os.path.basename(file_path)}\n\n")
        self.drop_zone.setAcceptDrops(False)
        self.report_viewer.setHtml("<h3><i>Agents are communicating. This may take 30-60 seconds...</i></h3>")

        # 3. Start Background Thread
        self.worker = AnalysisWorker(file_path)
        self.worker.finished.connect(self.on_analysis_finished)
        self.worker.error.connect(self.on_analysis_error)
        self.worker.start()

    def on_analysis_finished(self, report_md):
        """Triggered when the background thread completes successfully."""
        self.status_label.setText("Status: ✅ Analysis Complete!")
        self.status_label.setStyleSheet("color: #50fa7b;")
        
        # Convert Markdown to HTML for the QTextBrowser
        html_report = markdown.markdown(report_md, extensions=['tables', 'fenced_code'])
        
        # Inject some basic CSS for tables in the HTML
        styled_html = f"""
        <style>
            table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
            th, td {{ border: 1px solid #44475a; padding: 8px; text-align: left; }}
            th {{ background-color: #282a36; color: #64ffda; }}
            h1, h2, h3 {{ color: #8be9fd; }}
        </style>
        {html_report}
        """
        
        self.report_viewer.setHtml(styled_html)
        self.reset_drop_zone()

    def on_analysis_error(self, error_msg):
        """Triggered if the background thread raises an exception."""
        self.status_label.setText("Status: ❌ Error during analysis.")
        self.status_label.setStyleSheet("color: #ff5555;")
        
        # Catch Gemini quota errors specifically to give a better message
        if "429" in error_msg or "503" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
            QMessageBox.critical(
                self, 
                "API Overloaded", 
                "The Gemini AI API is currently overloaded or you have hit a rate limit.\n\n"
                f"Technical details: {error_msg[:100]}..."
            )
            self.report_viewer.setHtml(f"<h3 style='color:red;'>API Error</h3><p>{error_msg}</p>")
        else:
            QMessageBox.critical(self, "Analysis Failed", f"An error occurred:\n\n{error_msg}")
            self.report_viewer.setHtml(f"<h3 style='color:red;'>Error</h3><p>{error_msg}</p>")
            
        self.reset_drop_zone()

    def reset_drop_zone(self):
        """Re-enable the drop zone after processing."""
        self.drop_zone.setText("\n\n📥 Drag & Drop CT Scan Here\n(.png, .jpg)\n\n")
        self.drop_zone.setAcceptDrops(True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Apply a modern dark theme
    app.setStyleSheet(qdarktheme.load_stylesheet("dark"))
    
    window = MedicalAIWindow()
    window.show()
    sys.exit(app.exec())
