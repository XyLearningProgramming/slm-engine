//! Optional chat formatting for callers of the raw prompt API.

use crate::error::{Error, Result};
use crate::gguf::{Gguf, Value};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::Serde;
use minijinja::{Environment, ErrorKind, context};
use serde::Serialize;

const TEMPLATE: &str = "tokenizer.chat_template";

/// Render a new assistant turn by default, as in vLLM's chat renderer.
#[derive(Debug, Clone, Copy)]
pub struct ChatOptions<'a> {
    pub add_generation_prompt: bool,
    /// Leave this undefined to use the template's own policy.
    pub enable_thinking: Option<bool>,
    /// Tool definitions in the form expected by the model's template.
    pub tools: Option<&'a [serde_json::Value]>,
}

impl Default for ChatOptions<'_> {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            tools: None,
        }
    }
}

/// A compiled Jinja template. Keep one per model alongside the front end.
/// Raw prompts and the engine's tokenization path are independent of chat.
pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    /// Copy just the template and its special tokens before dropping the GGUF header.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let mut template = Self::new(gguf.string(TEMPLATE)?)?;
        for (name, key) in [
            ("bos_token", "tokenizer.ggml.bos_token_id"),
            ("eos_token", "tokenizer.ggml.eos_token_id"),
        ] {
            if gguf.get(key).is_some() {
                let id = gguf.u32(key)? as usize;
                let Some(Value::Array(tokens)) = gguf.get("tokenizer.ggml.tokens") else {
                    return Err(Error::Gguf("expected tokenizer.ggml.tokens array".into()));
                };
                let Some(Value::String(token)) = tokens.get(id) else {
                    return Err(Error::Gguf(format!("invalid token for {key}")));
                };
                template.env.add_global(name, token.as_str());
            }
        }
        Ok(template)
    }

    fn new(source: &str) -> Result<Self> {
        if source.trim().is_empty() {
            return Err(Error::Gguf(format!("empty {TEMPLATE}")));
        }
        let mut env = Environment::new();
        // Match the whitespace and Python string methods used by HF chat templates.
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(template_error)?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<String, minijinja::Error> {
                Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        // Templates come from the model file. Bound the work for each render.
        env.set_fuel(Some(500_000));
        env.add_template_owned(TEMPLATE, source.to_owned())
            .map_err(template_error)?;
        Ok(Self { env })
    }

    /// Render structured messages with `role` and `content` fields. Pass the
    /// result directly to `AsyncLLM` without adding delimiters or special tokens.
    pub fn render(&self, messages: &[impl Serialize], options: ChatOptions<'_>) -> Result<String> {
        if messages.is_empty() {
            return Err(Error::Tokenizer(
                "chat requires at least one message".into(),
            ));
        }
        let context = context! {
            messages => Serde(messages),
            add_generation_prompt => options.add_generation_prompt,
            enable_thinking => options.enable_thinking.map_or(minijinja::Value::UNDEFINED, Into::into),
            tools => options.tools.map_or(minijinja::Value::UNDEFINED, |tools| Serde(tools).into()),
        };
        self.env
            .get_template(TEMPLATE)
            .and_then(|template| template.render(context))
            .map_err(template_error)
    }
}

fn template_error(error: minijinja::Error) -> Error {
    Error::Tokenizer(format!("{TEMPLATE}: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn leave_unspecified_template_options_undefined() {
        let template = ChatTemplate::new(
            "{% if enable_thinking is defined %}{{ enable_thinking }}{% else %}unset{% endif %} {{ tools is defined }} {{ add_generation_prompt }}",
        )
        .unwrap();
        let messages = [json!({"role": "user", "content": "question"})];
        let render = |options| template.render(&messages, options).unwrap();
        assert_eq!(render(ChatOptions::default()), "unset False True");
        assert_eq!(
            render(ChatOptions {
                enable_thinking: Some(false),
                add_generation_prompt: false,
                tools: Some(&[]),
            }),
            "False True False"
        );
        assert_eq!(render(ChatOptions::default()), "unset False True");
    }

    #[test]
    fn invalid_or_excessive_templates_fail_without_a_fallback() {
        assert!(ChatTemplate::new("  ").is_err());
        assert!(ChatTemplate::new("{% if %}").is_err());
        let template = ChatTemplate::new("{% for i in range(1000000) %}x{% endfor %}").unwrap();
        let messages = [json!({"role":"user","content":"hello"})];
        assert!(template.render(&messages, ChatOptions::default()).is_err());
        assert!(
            template
                .render(&messages[..0], ChatOptions::default())
                .is_err()
        );
    }
}
