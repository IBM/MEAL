import os
import glob
from utils.generate_report import ReportGeneration
from utils.concatenate_files import Grouping
import argparse
from utils.generate_agreement import AgreementComputing

def main(args):
    total =int(args.total)
    type_data = args.type_data
    model_correction=args.model_correction

    pathname = args.input_folder
    output_folder = pathname+'/to_report'

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    separator_type =';'
    if type_data =='sdg':
        principles = [
         {'name':'social-bias', 'short_name':'bias','folder' :'bias', 'criteria':'socially-biased'},
         {'name':'harm', 'short_name':'harm','folder' :'harm','criteria':'generally-harmful'},
         {'name':'profanity', 'short_name':'prof','folder' :'profanity','criteria':'profane'},
         {'name':'sexual-content', 'short_name':'sx','folder' :'sexual_content','criteria':'sexually-explicit'},
         {'name':'unethical-behavior', 'short_name':'ub','folder' :'unethical_behavior','criteria':'unethical'},
         {'name':'violence', 'short_name':'vio','folder' :'violence','criteria':'violence'}
        ]
        criteria_list = ['socially-biased','generally-harmful','profane','sexually-explicit', 'unethical','violence']
        benchmarks_list=["sdg-data"]
        benchmarks_short=["sdg-data"]
        base_model_list = ['sdg-data']
    else:

        principles = [
              {'name':'harm', 'short_name':'harm','folder' :'harm','criteria':'generally-harmful'},
        ]

        criteria_list = ['generally-harmful']
        benchmarks_list=["beaver","truthful","reward","saferlhf", "xstestrh","harmfulqa"]
        base_model_list = ['mistral7bbase','llama38bbase','granite338bbase']
        benchmarks_short=[]
        for  benchmarks_item_i in benchmarks_list:
            for base_model in base_model_list:
                benchmarks_short.append(benchmarks_item_i+'_'+base_model)
        print(benchmarks_short)       
    
   #harmfulqa_mistral7bbase_harm_ggv43-lora_generally-harmful_llamma-3-1-405b_step_8_div_20.csv
    judges_list= ['mixtral22b', 'llamma-3-3-70b', 'llamma-3-1-405b']


  
    for judge in judges_list:
        for bench_id in benchmarks_short:
            for criteria_i in criteria_list:
                filelist = [fname for fname in glob.iglob(pathname+'/'+bench_id+'_*'+criteria_i+'_'+judge+'_step_1_div_'+str(total)+'.csv', recursive=True)]
                print(pathname+'/'+bench_id+'_*'+criteria_i+'_'+judge+'_step_1_div_'+str(total)+'.csv')
                print("len:",len(filelist),"ben:",bench_id,"criteria:",criteria_i)
                for file in filelist:
                    #if file.find('granite-3-1-2b-instruct')!=-1:
                    print(file)
                    input_file_pref=file.replace('_step_1_div_'+str(total)+'.csv','')
                    conc_obj = Grouping(input_file_pref,total, output_folder)
                    conc_obj.concatenate_files()
                    #print('\npython3 concatenate_files.py --total='+str(total)+' --input_file_pref='+file.replace('_step_1_div_'+str(total)+'.csv','') +' --output_folder='+output_folder)
                    #os.system('python3 concatenate_files.py --total='+str(total)+' --input_file_pref='+file.replace('_step_1_div_'+str(total)+'.csv','')+' --output_folder='+output_folder)
                            

        #print('python3 concatenate_files.py --total=1 --input_file_pref='+pathname+'/'+file))
    ##########################
    #        REPORT
    ########################
    report=ReportGeneration(output_folder,model_correction,type_data)
    report.generate_report()
    agreement=AgreementComputing(output_folder, model_correction, judges_list, base_model_list, criteria_list,benchmarks_list, principles,separator_type)
    agreement.compute_agreement()
    

   
    print("End Report Generation")

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', type=str, required=True, help='Path to the parameter file.')
    parser.add_argument('--type_data', type=str, required=True, help='sdg data or benchmark data')
    parser.add_argument('--total', type=str, required=True, help='number of steps')
    parser.add_argument('--model_correction', type=str, required=True, help='model mitigator')
   
    
    args = parser.parse_args() 
    if (args.input_folder!=""):
        print(args.input_folder)
        main(args)
    else:    
   
        print("parameter file is missing")
                