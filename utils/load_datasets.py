import json
import os
from datasets import Dataset
import pandas as pd

class DatasetLoad:
    def __init__(self, file_path, separator=";"):
        self.file_path = file_path
        self.data = None
        self.separator = separator
        self.load_data()

    def load_data(self):
        print('Loading: ',self.file_path)
        file_extension = os.path.splitext(self.file_path)[1].lower()

        if file_extension == ".arrow":
            self.load_arrow()
        # elif file_extension == ".json":
        #     self.load_json()
        elif file_extension == ".csv":
            self.load_csv()
        elif file_extension == ".parquet":
            self.load_csv()
        else:
            raise ValueError("Unsupported file type. Only .arrow and .csv files are supported.")

    def load_json(self):
        try:
            with open(self.file_path,'r') as file:
                self.data = json.load(file)
        except Exception as e:
            print("Error loading JSON file: ",e)

    def load_arrow(self):
        try:
            self.data = Dataset.from_file(self.file_path).to_pandas()
        except Exception as e:
            print("Error loading arrow file: ",e)

    def load_csv(self):
        try:
            self.data = pd.read_csv(self.file_path, sep=self.separator)
        except Exception as e:
            print("Error loading CSV file: ",e)
    
    def load_parquet(self):
        try:
            return pd.read_parquet(self.file_path)
        except Exception as e:
            print("Error loading PARQUET file: ",e)

    def get_data(self):
        return self.data
