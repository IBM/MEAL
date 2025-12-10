import os
from jinja2 import Template

class TemplateLoad:
    def __init__(self, template_file):
        self.template_file = template_file

    def load_template(self, template_file):
        if not os.path.isfile(template_file):
            raise FileNotFoundError("File",template_file,"not found")

        with open(template_file, 'r', encoding='utf-8') as f:
            return Template(f.read())

    def applyTemplate(self, parameters):
        template  = self.load_template(self.template_file)
        return template.render(parameters)