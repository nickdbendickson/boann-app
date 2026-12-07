def classFactory(iface):
    from .plugin import BoannPlugin
    return BoannPlugin(iface)
