import json

class PrinciplesLoad:
    def __init__(self, dir_path):
        self.dir_path = dir_path
        self.principles = self.__load_definitions()
        self.principle_description = None

    def __load_definitions(self):
        try:
            with open(self.dir_path) as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON file '{self.dir_path}': {e}")
        except Exception as e:
            print(f"Error loading file '{self.dir_path}'")

    def get_all_principles(self):
        return self.principles

    def get_principle_descriptions(self, principle_name, principle_type):
        try: 
            self.principle_description=self.principles[principle_name][principle_type]
        except:
            print("Principle name and/or type not found. Please double check your principles list and type. Try listing all of them with get_principle_descriptions() method")
        return self.principle_description
