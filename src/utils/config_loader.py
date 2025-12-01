import yaml


def load_config(config_path):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


class PersonDetector:
    def __init__(self, config):
        model_config = config["models"]["person_detector"]
        self.model_path = model_config["model_path"]
        self.confidence = model_config["confidence"]
