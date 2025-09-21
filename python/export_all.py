import torch
import sys
import os

# Add the current directory to sys.path to import model files
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def export_all_models():
    print("Exporting all models to ONNX format...")
    
    # Import and export model1
    try:
        from model1 import export_model as export_model1
        export_model1()
        print("Model1 exported successfully")
    except Exception as e:
        print(f"Error exporting model1: {e}")
    
    # Import and export model2
    try:
        from model2 import export_model as export_model2
        export_model2()
        print("Model2 exported successfully")
    except Exception as e:
        print(f"Error exporting model2: {e}")
    
    # Import and export model3
    try:
        from model3 import export_model as export_model3
        export_model3()
        print("Model3 exported successfully")
    except Exception as e:
        print(f"Error exporting model3: {e}")
    
    print("All models exported!")

if __name__ == "__main__":
    export_all_models()