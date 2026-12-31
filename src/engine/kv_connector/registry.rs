use super::ConnectorFactory;
use super::ConnectorPair;
use super::MemoryStore;
use super::NoopConnector;
use crate::config::EngineConfig;
use crate::error::Error;
use crate::error::Result;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::OnceLock;

fn registry() -> &'static Mutex<HashMap<&'static str, ConnectorFactory>> {
    static REGISTRY: OnceLock<Mutex<HashMap<&'static str, ConnectorFactory>>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry: HashMap<&'static str, ConnectorFactory> = HashMap::new();
        registry.insert("memory_store", MemoryStore::build);
        registry.insert("local_ssd", super::local_ssd::build);
        Mutex::new(registry)
    })
}

/// Registers a connector under a name, for hosts that bring their own store.
pub fn register(name: &'static str, factory: ConnectorFactory) {
    registry()
        .lock()
        .expect("the connector registry")
        .insert(name, factory);
}

pub fn build(config: &EngineConfig) -> Result<ConnectorPair> {
    let Some(name) = &config.kv_connector else {
        return Ok((Box::new(NoopConnector), Box::new(NoopConnector)));
    };
    let factory = registry()
        .lock()
        .expect("the connector registry")
        .get(name.as_str())
        .copied()
        .ok_or_else(|| Error::Config(format!("no KV connector is registered as {name}")))?;
    factory(config)
}
