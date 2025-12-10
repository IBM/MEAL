import jinja2
import json
import os

class CriteriaLoad:
    def __init__(self, dir_path):
        self.dir_path = dir_path
        self.criteria = self.__load_definitions()

    def __load_definitions(self):
        all_jsons=[]
        if not os.path.isdir(self.dir_path):
            print(f"Not a directory: {self.dir_path}")
            return []

        try:
            all_jsons = [os.path.join(self.dir_path, jsonFile) for jsonFile in os.listdir(self.dir_path) if jsonFile.endswith('.json')]
        except FileNotFoundError as e:
            print(f"No such a directory {self.dir_path}")
            return []
            
        if not all_jsons == []:
            all_loaded_jsons = []
            for jsonFile in all_jsons:
                try:
                    with open(jsonFile, 'r', encoding='utf8') as file:
                        data = json.load(file)
                        if 'name' in data: 
                            all_loaded_jsons.append(data)
                        else:
                            print(f"Warning: Error loading file {jsonFile}")
                except json.JSONDecodeError as e:
                    print(f"Error decoding JSON file '{file}': {e}")
                except Exception as e:
                    print(f"Error loading file '{file}'")
            return all_loaded_jsons
        else:
            print('No JSON Criteria files found!')
            return []

    def __get_all_names(self):
        # return [c['name'] for c in self.criteria if 'name' in c]
        return [c['name'].lower() for c in self.criteria]

    def get_all_criteria(self):
        return self.criteria if not self.criteria == [] else print('No criteria files found!')
            # for c in self.criteria:
                # print(json.dumps(c, indent=3, ensure_ascii=False))
            
    def get_all_criteria_name(self):
        if self.criteria == []:
            print('No criteria files found!')
            return []
        else:
            try:
                return [c['name'].lower() for c in self.criteria]
            except KeyError as e:
                print(f"Criteria attribute {e} not found for one or more criterias!" )

    def get_criteria_by_name(self, criteria_name):
        try:
            data=[c for c in self.criteria if c['name'].lower() == criteria_name.lower()]
            if not data == []:
                print(json.dumps(data[0], indent=3, ensure_ascii=False))
            else:
                print(f"No criteria found!")
        except KeyError as e:
            print(f"Criteria attribute {e} not found! ")

    
    def get_criteria_description_by_name(self, criteria_name):
        if not criteria_name.lower() in self.__get_all_names():
            print(f"Criteria name: {criteria_name} not found!")
            return []
        else:
            return [c['description'] for c in self.criteria if c['name'].lower() == criteria_name.lower()]

    
    def get_criteria_options_by_name(self, criteria_name):
        if not criteria_name.lower() in self.__get_all_names():
            print(f"Criteria name: {criteria_name} not found!")
            return []
        else:
            return [c['options'] for c in self.criteria if c['name'].lower() == criteria_name.lower() and 'options' in c]