import sys
import os
from whitebox_tools import WhiteboxTools

def main():
    wbt = WhiteboxTools()
    params = wbt.tool_parameters('raster_summary_stats')
    print(params)

if __name__ == "__main__":
    main() 