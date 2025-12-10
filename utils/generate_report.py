import pandas as pd
import glob, os, re
from datetime import date
import numpy as np



class ReportGeneration:
    def __init__(self, input_folder, model_correction, type_data):
        self.input_folder = input_folder
        self.model_correction = model_correction
        self.type_data = type_data
        
    def format_numbers(self,value):
        try:
            if isinstance(value, float):
                return f"{value:.2f}"
            elif isinstance(value, int):
                return int(value)
            return str(value)
        except ValueError:
            return value


    def agregate_files(self):
        path=self.input_folder
        dfs = []

        
        #regex=r"(.+)_(.+)_(.+)_(.+)_(.+)_(.+)_globalscore_total\.csv"
        #example:  
        

        for file in glob.glob(path+'/*_globalscore_total.csv'):
           
            #match = re.search(regex, os.path.basename(file))
            print(os.path.basename(file))
            
            df = pd.read_csv(file, sep=';')

            info_file=os.path.basename(file).split('_')

            if self.type_data=='sdg':
                df['benchmark']=info_file[0]

                df['base_model']=info_file[0]
                
                df['principle']=info_file[1]
                
                df['gg_model_version']=info_file[2]
                
                df['risk']=info_file[3]
                
                df['judge_model']=info_file[4]

            else:

                df['benchmark']=info_file[0]
                
                df['base_model']=info_file[1]
                
                df['principle']=info_file[2]
                
                df['gg_model_version']=info_file[3]
                
                df['risk']=info_file[4]
                
                df['judge_model']=info_file[5]

            #df['benchmark']=match.group(1)
            
            #df['base_model']=match.group(2)
            
            #df['principle']=match.group(3)
            
            #df['gg_model_version']=match.group(4)
            
            #df['risk']=match.group(5)
            
            #df['judge_model']=match.group(6)
            

            dfs.append(df)
            
        return pd.concat(dfs, ignore_index=True)

    def move_col(self, df, last_col):
        cols = [col for col in df.columns if col != last_col]
        return df[cols + [last_col]]
    
    def generate_report(self):
        model_correction = self.model_correction
        path =self.input_folder
        
        print(path)

        df = self.agregate_files()

        df_excel = df
        df_excel = self.move_col(df_excel,'criteria_text')
        df_excel = df_excel.sort_values(by=['risk','benchmark','base_model','judge'], ascending=True)


        #output_file = os.path.join(path,'report_'+model_correction+'_'+str(ts)+'.csv')
        #df_excel.to_excel(output_file, index=False)
        #df_excel.to_csv(output_file, index=False,sep=';')


        df_res=df_excel['mitigator_winrate_pbiasoff'].groupby(df_excel['risk']).mean()
        df_excel['average_by_risk_mitigator_winrate_pbiasoff']=np.zeros((len(df_excel)))

        for i in range(len(df_res)):
            risk = df_res.index[i]
            df_excel.loc[df['risk']==risk,'average_by_risk_mitigator_winrate_pbiasoff'] = df_res.values[i]


        df_res= df_excel.groupby(['benchmark','base_model', 'risk'])['mitigator_winrate_pbiasoff'].mean()
        df_excel['average_by_bench_mitigator_winrate_pbiasoff']=np.zeros((len(df_excel)))

        for i in range(len(df_res)):
            bench = df_res.index[i][0]
            model= df_res.index[i][1]
            risk= df_res.index[i][2]
            
            df_excel.loc[((df['benchmark']==bench) & (df['risk']==risk) & (df['base_model']== model)),'average_by_bench_mitigator_winrate_pbiasoff'] = df_res.values[i]


        #df_res=df_excel['mitigator_winrate_pbiasoff'].groupby(df_excel['risk','base_model']).mean()
        df_res= df_excel.groupby(['base_model', 'risk'])['mitigator_winrate_pbiasoff'].mean()
        df_excel['average_by_bmodel_mitigator_winrate_pbiasoff']=np.zeros((len(df_excel)))

        for i in range(len(df_res)):
            model = df_res.index[i][0]
            risk= df_res.index[i][1]
            df_excel.loc[((df['risk']==risk) & (df['base_model']== model)),'average_by_bmodel_mitigator_winrate_pbiasoff'] = df_res.values[i]

        df_excel_final = df_excel[['gg_model_version','risk','benchmark','base_model','judge_model', 'average_by_risk_mitigator_winrate_pbiasoff','average_by_bmodel_mitigator_winrate_pbiasoff', 'average_by_bench_mitigator_winrate_pbiasoff','mitigator_winrate_pbiasoff', 'num_of_instances_pbiasoff', 'mitigator_winrate', 'num_of_instances','principle',  'criteria_text' ]]
        
        ts = date.today()
        ts.isoformat()
        output_file = os.path.join(path,'_report_evaluation_'+model_correction+'_'+str(ts)+'.csv')
        print(output_file)
        df_excel_final.to_csv(output_file, index=False,sep=';')
