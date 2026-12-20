SEED = 49
TILE = 64
CROP = 32
BATCH_SIZE = 64 # options: 32/64/128/256
SHUFFLE_BUFF = 2048
DATA_DIR = "../data"
INPUT_FEATURES = ['elevation', # min = 0.1 percentile, max = 99.9 percentile
                  'pdsi', # Palmer Drought Severity Index, min = 0.1 percentile, max = 99.9 percentile
                  'NDVI', # Scale Factor = 0.0001, min = -10000, max = 10000
                  'pr', # Precipitation in mm, min = 0.0, max = 99.9 percentile
                  'sph', # Specific humidity, min = 0.0, max = 1.0
                  'th', # Wind direction in degrees clockwise from north, min = 0.0, max = 360.0
                  'tmmn', # Min temperature in Kelvin. In the authors' repository min = -20 degree C = 253.2 (I use min = 243.2), max = 99.9 percentile
                  'tmmx', # Max temperature in Kelvin, same
                  'vs', # Wind velocity, min = 0.0, max = 99.9 percentile
                  'erc', # NFDRS fire danger index energy release component expressed in BTU's per square foot, min = 0.0, max = 99.9 percentile
                  'population', # min = 0.0, max = 99.9 percentile
                  'PrevFireMask']
OUTPUT_FEATURES = ['FireMask']
CLIP_BORDERS = {
    'elevation': [-float('inf'), float('inf')],
    'pdsi': [-10.0, 10.0], # Theoretical min and max for this index
    'NDVI': [-10000.0, 10000.0],
    'pr': [0.0, float('inf')],
    'sph': [0.0, 1.0],
    'th': [0.0, 360.0],
    'tmmn': [243.2, float('inf')],
    'tmmx': [243.2, float('inf')],
    'vs': [0.0, float('inf')],
    'erc': [0.0, float('inf')],
    'population': [0.0, float('inf')]
}
FIRE_WEIGHT = 3.0
OUT_DIR = 'results'
