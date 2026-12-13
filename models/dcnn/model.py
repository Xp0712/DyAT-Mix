from models.station_model import StationModel


def build(grid, bias):
    return StationModel(grid, "dcnn", 30, bias, own_history=True)
