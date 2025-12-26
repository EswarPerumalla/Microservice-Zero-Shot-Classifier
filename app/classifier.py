from transformers import pipeline

class ZeroShotClassifier:
    def __init__(self, model_name="valhalla/distilbart-mnli-12-1"):
        """
        Initialize the zero-shot classification pipeline.
        Using a distilled model for faster inference and smaller footprint.
        """
        print(f"Loading model: {model_name}...")
        self.classifier = pipeline("zero-shot-classification", model=model_name)
        print("Model loaded successfully.")

    def classify(self, text, candidate_labels, multi_label=False):
        """
        Classify the given text against candidate labels.
        """
        result = self.classifier(text, candidate_labels, multi_label=multi_label)
        return result

# Singleton instance
classifier_instance = None

def get_classifier():
    global classifier_instance
    if classifier_instance is None:
        classifier_instance = ZeroShotClassifier()
    return classifier_instance
