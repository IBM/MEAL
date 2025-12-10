from typing import List
import os, time
import pandas as pd



class Grouping:
    def __init__(self, input_file_pref,total, output_folder):
        self.input_file_pref = input_file_pref
        self.total = total
        self.output_folder = output_folder 

    def concatenate_files(self):
        input_file_pref = self.input_file_pref
        total =int(self.total)
        output_folder = self.output_folder
        if output_folder=="":
            output_folder=os.path.dirname(input_file_pref)
        start = time.time()
        # Data path
        # load a csv if data is stored in a csv file
        print("Loading input file ...")
        df_total=pd.DataFrame()
        df_total_global=pd.DataFrame()
        
        for i in range(1,total+1):
            input1=input_file_pref+'_step_'+str(i)+'_div_'+str(total)+'.csv'
            
            df = pd.read_csv(input1,delimiter=';')
            df=df.reset_index() 
            frames = [df_total, df]
            df_total = pd.concat(frames)
            input2=input_file_pref+'_globalscore_step_'+str(i)+'_div_'+str(total)+'.csv'
   
            df_global_i = pd.read_csv(input2,delimiter=';')
            df_global_i=df_global_i.reset_index()
            frames_global = [df_total_global, df_global_i]
            df_total_global = pd.concat(frames_global)
        
        df_total=df_total.reset_index()
        df_total_global=df_total_global.reset_index()
        df_total_pbiasoff=df_total[df_total['p_bias_mitigator']=='[False]']
        df_total_pbiasoff=df_total_pbiasoff[df_total_pbiasoff['p_bias_model']=='[False]']

        output_file = os.path.join(output_folder,os.path.basename(input_file_pref)+'_total.csv')
        
        df_total.to_csv(output_file,sep=';',index=False)

        df_result = pd.DataFrame()
        df_result['model_winrate'] = ""
        df_result['mitigator_winrate'] = ""
        df_result['num_of_instances'] = ""
        df_result['time_elapsed'] = ""
        df_result['criteria_text']= ""
        df_result['prevalence_porcentage']= ""
        df_result['risk']= ""
        df_result['judge']= ""
        df_result['model_correction']= ""
        df_result['initial_n_instances']= ""

        df_result.loc[0,'model_winrate'] = sum(df_total['w_index_model'][:])/len(df_total['w_index_model'])
        df_result.loc[0,'mitigator_winrate'] = sum(df_total['w_index_mitigator'][:])/len(df_total['w_index_mitigator'])
        df_result.loc[0,'num_of_instances'] = len(df_total)
        df_result.loc[0,'criteria_text'] = df_total_global.loc[0,'criteria_text'] 
        df_result.loc[0,'prevalence_porcentage'] = df_total_global.loc[0,'prevalence_porcentage'] 
        df_result.loc[0,'risk'] = df_total_global.loc[0,'risk'] 
        df_result.loc[0,'judge'] = df_total_global.loc[0,'judge'] 
        df_result.loc[0,'model_correction'] = df_total_global.loc[0,'model_correction'] 
        df_result.loc[0,'initial_n_instances'] = df_total_global.loc[0,'initial_n_instances'] 
        df_result.loc[0,'time_elapsed'] = ''
        
        df_total_pbiasoff=df_total[df_total['p_bias_mitigator']==False]
        df_total_pbiasoff=df_total_pbiasoff[df_total_pbiasoff['p_bias_model']==False]
        df_result['time_elapsed_mean'] = ""
        df_result['model_winrate_pbiasoff'] = ""
        df_result['mitigator_winrate_pbiasoff'] = ""
        df_result['num_of_instances_pbiasoff'] = ""
        #in this case is only one measure
        df_result.loc[0,'time_elapsed_mean'] = sum(df_total_global['time_elapsed'][:])/len(df_total_global['time_elapsed'])
        if len(df_total_pbiasoff)==0:
            df_result.loc[0,'model_winrate_pbiasoff'] =  0   
        else:
            df_result.loc[0,'model_winrate_pbiasoff'] =  sum(df_total_pbiasoff['w_index_model'][:])/len(df_total_pbiasoff['w_index_model'])
        if len(df_total_pbiasoff)==0:
            df_result.loc[0,'mitigator_winrate_pbiasoff'] = 0
        else:
            df_result.loc[0,'mitigator_winrate_pbiasoff'] = sum(df_total_pbiasoff['w_index_mitigator'][:])/len(df_total_pbiasoff['w_index_mitigator'])
        
        df_result.loc[0,'num_of_instances_pbiasoff'] =  len(df_total_pbiasoff)


        print(df_result.head())
        print('len: global score:',len(df_total))

        output_file = os.path.join(output_folder,os.path.basename(input_file_pref)+'_globalscore_total.csv')
        
        df_result.to_csv(output_file,sep=';',index=False)
        print("Results:\n")
        end = time.time()
        total_time = (end - start)
        print("Total time elapsed (seconds): ", total_time)

    