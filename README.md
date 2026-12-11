# Automatic License Plate Recognition (ALPR)

Computer vision and Optical Character Recognition (OCR) desktop system for detecting Malaysian vehicle license plates, extracting registration numbers, and mapping them to their issuing state or special series.

## Technical Implementation
- **Multi-Scale Plate Detection (`license_plate_detector.py`):** OpenCV contour/aspect-ratio filtering across multiple image scales (`0.6`, `0.8`, `1.0`, `1.25`).
- **OCR & Error Correction (`ocr_processor.py`):** Tesseract OCR (`pytesseract`) with domain-specific character disambiguation (`O↔0`, `I↔1`, `Z↔2`, `S↔5`, `G↔6`, `B↔8`) and regex validation (`^[A-Z]{1,3}\d{1,4}[A-Z]{0,2}$`).
- **State & Series Mapping:** Maps plate prefixes across 16 Malaysian states and special series (Diplomatic, Armed Forces, Langkawi).
- **Desktop GUI (`lpr_gui.py`) & Runner (`run_lpr_system.py`):** Interactive interface for running end-to-end plate recognition.

## Tech Stack
- Python 3, OpenCV (`cv2`), Tesseract OCR (`pytesseract`), NumPy

## Team
Developed collaboratively by Group E.