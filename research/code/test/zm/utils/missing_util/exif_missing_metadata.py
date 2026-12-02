import subprocess
import os
import glob
import pandas as pd
from tqdm import tqdm
from utils.util import model_util as mu

class ExifTool(object):
    sentinel = "{ready}\n"

    def __init__(self, executable="/usr/bin/exiftool"):
        self.executable = executable
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            [
                self.executable,
                #"-s3",
                "-GPSLatitude",
                "-GPSLongitude",
                "-DateTimeOriginal",
                "-UserComment",
                "-stay_open",
                "True",
                "-@",
                "-",
            ],
            universal_newlines=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.process.stdin.write("-stay_open\nFalse\n")
        self.process.stdin.flush()

    def execute(self, *args):
        args = args + ("-execute\n",)
        self.process.stdin.write(str.join("\n", args))
        self.process.stdin.flush()
        output = ""
        fd = self.process.stdout.fileno()
        while not output.endswith(self.sentinel):
            output += os.read(fd, 4096).decode("utf-8")
            print(output)
        return output[: -len(self.sentinel)]

    def get_metadata(self, *filenames):
        print('----->')
        return self.execute("-S", "-f", "-csv", "-n", *filenames)


# recursive call to get all video filenames, to be replaced by parquet generator
# def getRecursive(rootDir, chunk_size=10):
#     f_list = []
#     for fn in glob.iglob(rootDir + "/**/*", recursive=True):
#         if not os.path.isdir(os.path.abspath(fn)):
#             f_list.append(os.path.abspath(fn))
#     for i in range(0, len(f_list), chunk_size):
#         yield f_list[i : i + chunk_size]


def create_missing_metadata(fname, root):
    print(f"---> {fname} --- {root}")
    if os.path.exists(fname):
        os.remove(fname)
    img_iterator = mu.getRecursive(root, chunk_size=10)
    #nfiles = len(mu.getFiles(rootDir=root))
    #print("--->", nfiles)
    with open(fname, "a") as f:
        for ilist in img_iterator:
            #print(f'--> {ilist}')
            with ExifTool() as et:
                mdata = et.get_metadata(*ilist)
                #print(f"^^^ {mdata}")
                f.write(mdata)
    f.close()


def get_missing_metadata_dataframe(fname):
    df = pd.read_csv(fname)
    dfr = df[
        (
            (df["SourceFile"] != "SourceFile")
            & (df["GPSLongitude"] != "GPSLongitude")
            & (df["GPSLatitude"] != "GPSLatitude")
            & (df["DateTimeOriginal"] != "DateTimeOriginal")
        )
    ]
    dfr.to_csv(fname)
    return dfr.values.tolist()


# if __name__ == "__main__":
#     root = "/home/madhekar/work/home-media-app/data/input-data/img/madhekar"
#     out_file = "out.csv"

#     create_missing_metadata(out_file, root)

#     df = get_missing_metadata_dataframe(out_file)

#     print(df)


# def execute(source_name):

#     sm.add_messages("metadata", "s| starting to analyze missing metadata files...")

#     imp, ivmp, mmp, mvmp, mmf,mvmf, mvmff, mmff= config.missing_metadata_config_load()

#     input_video_path = os.path.join(imp, source_name)
#     #clean empty folders if any
#     #ss.remove_empty_files_and_folders(input_video_path) #remove_empty_folders(input_video_path) 

#     output_file_path = os.path.join(mmp, source_name)
#     ss.create_folder(output_file_path)
        
#     out_file = os.path.join(output_file_path, mmf)    
    
#     emm.create_missing_metadata(out_file, input_video_path)

#     emm.get_missing_metadata_dataframe(out_file)

#     filter_missing_video_data(os.path.join(output_file_path, mmf), os.path.join(output_file_path, mmff))

#     create_missing_report(os.path.join(output_file_path, mmf))