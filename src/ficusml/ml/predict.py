import pandas as pd
from catboost import CatBoostClassifier
import os

class RiskPredictor:
    def __init__(self, model_path=None):
        if model_path is None:
            # Calea implicita in structura FicusML
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
            model_path = os.path.join(base_dir, 'models/cb_model.cbm')
            
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modelul nu a fost gasit la {model_path}")
            
        self.model = CatBoostClassifier()
        self.model.load_model(model_path)
        
    def predict(self, data: pd.DataFrame):
        """
        Returneaza predictia (yes/no) si probabilitatile.
        """
        prediction = self.model.predict(data)[0]
        probabilities = self.model.predict_proba(data)[0]
        
        return {
            "prediction": "yes" if prediction == 1 else "no",
            "probabilities": {
                "no": float(probabilities[0]),
                "yes": float(probabilities[1])
            }
        }

if __name__ == "__main__":
    # Exemplu de utilizare
    predictor = RiskPredictor()
    # Mock data bazat pe structura telecom
    sample_data = pd.DataFrame([{
        'state': 'KS',
        'account_length': 128,
        'area_code': 'area_code_415',
        'international_plan': 'no',
        'voice_mail_plan': 'yes',
        'number_vmail_messages': 25,
        'total_day_minutes': 265.1,
        'total_day_calls': 110,
        'total_eve_minutes': 197.4,
        'total_eve_calls': 99,
        'total_night_minutes': 244.7,
        'total_night_calls': 91,
        'total_intl_minutes': 10.0,
        'total_intl_calls': 3,
        'number_customer_service_calls': 1
    }])
    
    result = predictor.predict(sample_data)
    print(result)
