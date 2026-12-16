// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Original pure-Rust implementation for the Pure-Rust MuJoCo workspace.
// Not affiliated with or endorsed by Google DeepMind.

//! Zero-dependency pure-Rust XML 1.0 DOM parser and formatted serializer.
//!
//! Used by the MJCF reader/writer, URDF importer, and MJZ archive path rewriter with
//! `#![forbid(unsafe_code)]`, iterative parsing (no stack recursion), line-number tracking,
//! entity decoding, CDATA support, and `<include>` wrapper transparency.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::missing_errors_doc,
    clippy::too_many_lines
)]

use core::fmt;

/// Maximum allowed XML element nesting depth before returning a parse error.
pub const MAX_XML_DEPTH: usize = 2048;

/// Error returned by XML parsing, MJCF/URDF reading, MJCF writing, or MJZ archive I/O.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmlError {
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional 1-based XML line number where the error occurred.
    pub line: usize,
    /// Optional XML element tag where the error occurred.
    pub element: String,
}

impl XmlError {
    /// Construct a plain XML error without line or element context.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            line: 0,
            element: String::new(),
        }
    }

    /// Construct an XML error anchored at a 1-based line number.
    #[must_use]
    pub fn at_line(line: usize, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            line,
            element: String::new(),
        }
    }

    /// Construct an XML error anchored at a parsed [`XmlElement`].
    #[must_use]
    pub fn at_elem(elem: &XmlElement, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            line: elem.line,
            element: elem.tag.clone(),
        }
    }
}

impl fmt::Display for XmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "XML Error: {}", self.message)?;
        if !self.element.is_empty() && self.line > 0 {
            write!(f, "\nElement '{}', line {}", self.element, self.line)?;
        } else if !self.element.is_empty() {
            write!(f, "\nElement '{}'", self.element)?;
        } else if self.line > 0 {
            write!(f, "\nLine {}", self.line)?;
        }
        Ok(())
    }
}

impl std::error::Error for XmlError {}

impl From<XmlError> for crate::defaults::SpecError {
    fn from(err: XmlError) -> Self {
        let info = if !err.element.is_empty() && err.line > 0 {
            format!("element '{}', line {}", err.element, err.line)
        } else if err.line > 0 {
            format!("line {}", err.line)
        } else {
            String::new()
        };
        Self::new(err.message).with_info(info)
    }
}

/// Child node inside an [`XmlElement`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XmlNode {
    /// Nested element.
    Element(XmlElement),
    /// Plain text content.
    Text(String),
    /// Raw `<![CDATA[...]]>` text content.
    CData(String),
    /// XML `<!-- ... -->` comment.
    Comment(String),
}

/// Parsed or constructed XML element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmlElement {
    /// Element tag name.
    pub tag: String,
    /// Ordered `(name, decoded_value)` attribute pairs.
    pub attrs: Vec<(String, String)>,
    /// Ordered child nodes.
    pub children: Vec<XmlNode>,
    /// 1-based line number from source XML (`0` if constructed programmatically).
    pub line: usize,
    /// Directory associated with an expanded `<include>` wrapper element.
    pub include_dir: Option<String>,
}

impl XmlElement {
    /// Create a new empty XML element with the given tag name.
    #[must_use]
    pub fn new(tag: impl Into<String>) -> Self {
        Self {
            tag: tag.into(),
            attrs: Vec::new(),
            children: Vec::new(),
            line: 0,
            include_dir: None,
        }
    }

    /// Look up an attribute value by exact name.
    #[must_use]
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    /// Return `true` if an attribute with the given name is present.
    #[must_use]
    pub fn has_attr(&self, name: &str) -> bool {
        self.attrs.iter().any(|(k, _)| k == name)
    }

    /// Set or replace an attribute value.
    pub fn set_attr(&mut self, name: impl Into<String>, value: impl Into<String>) {
        let name = name.into();
        let value = value.into();
        if let Some((_, existing)) = self.attrs.iter_mut().find(|(k, _)| *k == name) {
            *existing = value;
        } else {
            self.attrs.push((name, value));
        }
    }

    /// Append a child element and return a mutable reference to it.
    pub fn push_child(&mut self, child: XmlElement) -> &mut XmlElement {
        self.children.push(XmlNode::Element(child));
        match self.children.last_mut() {
            Some(XmlNode::Element(e)) => e,
            _ => unreachable!(),
        }
    }

    /// Append a comment node.
    pub fn push_comment(&mut self, text: impl Into<String>) {
        self.children.push(XmlNode::Comment(text.into()));
    }

    /// Append a CDATA node.
    pub fn push_cdata(&mut self, text: impl Into<String>) {
        self.children.push(XmlNode::CData(text.into()));
    }

    /// Return `true` if this element has any non-whitespace child nodes (used for `<include>` check).
    #[must_use]
    pub fn has_any_children(&self) -> bool {
        self.children.iter().any(|node| match node {
            XmlNode::Text(t) => !t.trim().is_empty(),
            XmlNode::Element(_) | XmlNode::CData(_) | XmlNode::Comment(_) => true,
        })
    }

    /// Return `true` if this element has no child elements and no attributes.
    #[must_use]
    pub fn is_empty_element(&self) -> bool {
        self.attrs.is_empty() && self.children.is_empty()
    }

    /// Return the first comment child text if the very first significant node is a comment.
    #[must_use]
    pub fn leading_comment(&self) -> Option<&str> {
        for child in &self.children {
            match child {
                XmlNode::Text(t) if t.trim().is_empty() => {}
                XmlNode::Comment(c) => return Some(c.as_str()),
                _ => return None,
            }
        }
        None
    }

    /// Collect all direct child elements, transparently descending into expanded `<include>` nodes
    /// (matching `FirstChildElement` / `NextSiblingElement` in `src/xml/xml_util.cc`).
    #[must_use]
    pub fn child_elements(&self) -> Vec<&XmlElement> {
        let mut out = Vec::new();
        self.collect_child_elements(&mut out, None);
        out
    }

    /// Collect direct child elements with the given tag name, descending transparently into `<include>`.
    #[must_use]
    pub fn child_elements_named(&self, tag: &str) -> Vec<&XmlElement> {
        let mut out = Vec::new();
        self.collect_child_elements(&mut out, Some(tag));
        out
    }

    /// Collect direct child elements paired with the enclosing `<include>` directory override (if any).
    #[must_use]
    pub fn child_elements_with_dir<'a>(
        &'a self,
        inherited_dir: Option<&'a str>,
    ) -> Vec<(&'a XmlElement, Option<&'a str>)> {
        let mut out = Vec::new();
        self.collect_child_elements_with_dir(inherited_dir, &mut out);
        out
    }

    fn collect_child_elements<'a>(&'a self, out: &mut Vec<&'a XmlElement>, filter: Option<&str>) {
        for node in &self.children {
            if let XmlNode::Element(elem) = node {
                if elem.tag == "include" {
                    elem.collect_child_elements(out, filter);
                } else if filter.is_none_or(|t| elem.tag == t) {
                    out.push(elem);
                }
            }
        }
    }

    fn collect_child_elements_with_dir<'a>(
        &'a self,
        dir: Option<&'a str>,
        out: &mut Vec<(&'a XmlElement, Option<&'a str>)>,
    ) {
        for node in &self.children {
            if let XmlNode::Element(elem) = node {
                if elem.tag == "include" {
                    let next_dir = elem.include_dir.as_deref().or(dir);
                    elem.collect_child_elements_with_dir(next_dir, out);
                } else {
                    out.push((elem, dir));
                }
            }
        }
    }

    /// Return the first matching child element (descending transparently into `<include>`).
    #[must_use]
    pub fn first_child_named(&self, tag: &str) -> Option<&XmlElement> {
        for node in &self.children {
            if let XmlNode::Element(elem) = node {
                if elem.tag == "include" {
                    if let Some(found) = elem.first_child_named(tag) {
                        return Some(found);
                    }
                } else if elem.tag == tag {
                    return Some(elem);
                }
            }
        }
        None
    }

    /// Find a unique direct child element with the given tag (`mjXUtil::FindSubElem`).
    ///
    /// Returns an error if the element appears more than once or is `required` and absent.
    pub fn find_sub_elem(
        &self,
        name: &str,
        required: bool,
    ) -> Result<Option<&XmlElement>, XmlError> {
        let mut found: Option<&XmlElement> = None;
        for child in self.child_elements() {
            if child.tag == name {
                if let Some(first) = found {
                    return Err(XmlError::at_elem(
                        first,
                        format!("repeated element: '{name}'"),
                    ));
                }
                found = Some(child);
            }
        }
        if required && found.is_none() {
            return Err(XmlError::at_elem(
                self,
                format!("missing element: '{name}'"),
            ));
        }
        Ok(found)
    }

    /// Collect all CDATA sections directly inside this element.
    #[must_use]
    pub fn cdata_sections(&self) -> Vec<&str> {
        self.children
            .iter()
            .filter_map(|n| match n {
                XmlNode::CData(s) => Some(s.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Serialize this element tree to a 2-space-indented XML string.
    #[must_use]
    pub fn to_xml_string(&self, mujoco_section_spacing: bool) -> String {
        let mut out = String::new();
        self.write_indented(&mut out, 0);
        out.push('\n');
        if mujoco_section_spacing {
            insert_mujoco_section_spacing(&mut out);
        }
        out
    }

    fn write_indented(&self, out: &mut String, depth: usize) {
        for _ in 0..depth {
            out.push_str("  ");
        }
        out.push('<');
        out.push_str(&self.tag);
        for (k, v) in &self.attrs {
            out.push(' ');
            out.push_str(k);
            out.push_str("=\"");
            write_escaped_attr(out, v);
            out.push('"');
        }

        if self.children.is_empty() {
            out.push_str("/>");
            return;
        }

        // Single CDATA or Text child stays inline (matching MuJoCo <text><![CDATA[...]]></text>).
        if self.children.len() == 1 {
            match &self.children[0] {
                XmlNode::CData(c) => {
                    out.push_str("><![CDATA[");
                    out.push_str(c);
                    out.push_str("]]></");
                    out.push_str(&self.tag);
                    out.push('>');
                    return;
                }
                XmlNode::Text(t) => {
                    out.push('>');
                    write_escaped_text(out, t);
                    out.push_str("</");
                    out.push_str(&self.tag);
                    out.push('>');
                    return;
                }
                XmlNode::Element(_) | XmlNode::Comment(_) => {}
            }
        }

        out.push('>');
        for child in &self.children {
            out.push('\n');
            match child {
                XmlNode::Element(el) => el.write_indented(out, depth + 1),
                XmlNode::Comment(c) => {
                    for _ in 0..=depth {
                        out.push_str("  ");
                    }
                    out.push_str("<!--");
                    out.push_str(c);
                    out.push_str("-->");
                }
                XmlNode::CData(c) => {
                    for _ in 0..=depth {
                        out.push_str("  ");
                    }
                    out.push_str("<![CDATA[");
                    out.push_str(c);
                    out.push_str("]]>");
                }
                XmlNode::Text(t) => {
                    for _ in 0..=depth {
                        out.push_str("  ");
                    }
                    write_escaped_text(out, t);
                }
            }
        }
        out.push('\n');
        for _ in 0..depth {
            out.push_str("  ");
        }
        out.push_str("</");
        out.push_str(&self.tag);
        out.push('>');
    }
}

fn write_escaped_attr(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
}

fn write_escaped_text(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

/// Insert blank lines before top-level MJCF section headers matching `WriteDoc` in `xml_native_writer.cc`.
fn insert_mujoco_section_spacing(xml: &mut String) {
    const SECTIONS: [&str; 17] = [
        "  <actuator",
        "  <asset",
        "  <compiler",
        "  <contact>",
        "  <custom",
        "  <default>",
        "  <deformable",
        "  <equality",
        "  <extension",
        "  <keyframe",
        "  <option",
        "  <sensor",
        "  <size",
        "  <statistic",
        "  <tendon",
        "  <visual",
        "  <worldbody",
    ];
    let mut lines: Vec<&str> = xml.lines().collect();
    let mut out = String::with_capacity(xml.len() + 64);
    let mut seen_first_section = false;
    for (idx, line) in lines.drain(..).enumerate() {
        let is_section = SECTIONS.iter().any(|prefix| line.starts_with(prefix));
        if is_section {
            if seen_first_section {
                out.push('\n');
            }
            seen_first_section = true;
        }
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(line);
    }
    out.push('\n');
    *xml = out;
}

/// Parsed XML document rooted at a single top-level [`XmlElement`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmlDoc {
    /// Root element of the document.
    pub root: XmlElement,
}

impl XmlDoc {
    /// Parse an XML 1.0 document from `input` iteratively.
    pub fn parse(input: &str) -> Result<Self, XmlError> {
        let src = input.strip_prefix('\u{feff}').unwrap_or(input);
        let mut parser = Parser::new(src);
        let root = parser.parse_document()?;
        Ok(Self { root })
    }
}

// ------------------------------------ Iterative XML Parser ---------------------------------------

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Parser<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    #[inline]
    const fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    #[inline]
    fn starts_with(&self, s: &str) -> bool {
        self.rest().starts_with(s)
    }

    fn advance_bytes(&mut self, n: usize) {
        for &b in &self.bytes[self.pos..self.pos + n] {
            if b == b'\n' {
                self.line += 1;
            }
        }
        self.pos += n;
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                if b == b'\n' {
                    self.line += 1;
                }
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_document(&mut self) -> Result<XmlElement, XmlError> {
        let mut stack: Vec<XmlElement> = Vec::new();
        let mut root: Option<XmlElement> = None;

        while !self.is_eof() {
            if self.peek() == Some(b'<') {
                if self.starts_with("<!--") {
                    let comment = self.parse_comment()?;
                    if let Some(top) = stack.last_mut() {
                        top.children.push(XmlNode::Comment(comment));
                    }
                } else if self.starts_with("<![CDATA[") {
                    let cdata = self.parse_cdata()?;
                    if let Some(top) = stack.last_mut() {
                        top.children.push(XmlNode::CData(cdata));
                    } else {
                        return Err(XmlError::at_line(
                            self.line,
                            "CDATA section outside root element",
                        ));
                    }
                } else if self.starts_with("<?") {
                    self.skip_pi()?;
                } else if self.starts_with("<!DOCTYPE") || self.starts_with("<!doctype") {
                    self.skip_doctype()?;
                } else if self.starts_with("</") {
                    let close_line = self.line;
                    let close_name = self.parse_closing_tag()?;
                    let Some(finished) = stack.pop() else {
                        return Err(XmlError::at_line(
                            close_line,
                            format!("unexpected closing tag '</{close_name}>'"),
                        ));
                    };
                    if finished.tag != close_name {
                        return Err(XmlError::at_line(
                            close_line,
                            format!(
                                "mismatched closing tag '</{close_name}>', expected '</{}>'",
                                finished.tag
                            ),
                        ));
                    }
                    if let Some(parent) = stack.last_mut() {
                        parent.children.push(XmlNode::Element(finished));
                    } else {
                        root = Some(finished);
                    }
                } else {
                    if root.is_some() && stack.is_empty() {
                        return Err(XmlError::at_line(
                            self.line,
                            "multiple root elements in XML document",
                        ));
                    }
                    let (elem, self_closing) = self.parse_opening_tag()?;
                    if self_closing {
                        if let Some(parent) = stack.last_mut() {
                            parent.children.push(XmlNode::Element(elem));
                        } else {
                            root = Some(elem);
                        }
                    } else {
                        if stack.len() >= MAX_XML_DEPTH {
                            return Err(XmlError::at_elem(
                                &elem,
                                format!("XML nesting depth exceeds limit ({MAX_XML_DEPTH})"),
                            ));
                        }
                        stack.push(elem);
                    }
                }
            } else {
                let start = self.pos;
                let text_line = self.line;
                while let Some(b) = self.peek() {
                    if b == b'<' {
                        break;
                    }
                    if b == b'\n' {
                        self.line += 1;
                    }
                    self.pos += 1;
                }
                let raw = &self.src[start..self.pos];
                if let Some(top) = stack.last_mut() {
                    if !raw.trim().is_empty() {
                        let decoded = decode_entities(raw, text_line)?;
                        top.children.push(XmlNode::Text(decoded));
                    }
                } else if !raw.trim().is_empty() {
                    return Err(XmlError::at_line(
                        text_line,
                        "unexpected character data outside root element",
                    ));
                }
            }
        }

        if let Some(unclosed) = stack.last() {
            return Err(XmlError::at_elem(
                unclosed,
                format!("unclosed element '<{}>'", unclosed.tag),
            ));
        }

        root.ok_or_else(|| XmlError::new("XML root element not found"))
    }

    fn parse_comment(&mut self) -> Result<String, XmlError> {
        let start_line = self.line;
        self.advance_bytes(4); // "<!--"
        let start = self.pos;
        if let Some(rel) = self.rest().find("-->") {
            let content = self.src[start..start + rel].to_owned();
            self.advance_bytes(rel + 3);
            Ok(content)
        } else {
            Err(XmlError::at_line(start_line, "unterminated XML comment"))
        }
    }

    fn parse_cdata(&mut self) -> Result<String, XmlError> {
        let start_line = self.line;
        self.advance_bytes(9); // "<![CDATA["
        let start = self.pos;
        if let Some(rel) = self.rest().find("]]>") {
            let content = self.src[start..start + rel].to_owned();
            self.advance_bytes(rel + 3);
            Ok(content)
        } else {
            Err(XmlError::at_line(start_line, "unterminated CDATA section"))
        }
    }

    fn skip_pi(&mut self) -> Result<(), XmlError> {
        let start_line = self.line;
        self.advance_bytes(2); // "<?"
        if let Some(rel) = self.rest().find("?>") {
            self.advance_bytes(rel + 2);
            Ok(())
        } else {
            Err(XmlError::at_line(
                start_line,
                "unterminated processing instruction",
            ))
        }
    }

    fn skip_doctype(&mut self) -> Result<(), XmlError> {
        let start_line = self.line;
        self.advance_bytes(9); // "<!DOCTYPE"
        let mut depth = 1_usize;
        let mut quote: Option<u8> = None;
        while let Some(b) = self.peek() {
            self.advance_bytes(1);
            if let Some(q) = quote {
                if b == q {
                    quote = None;
                }
                continue;
            }
            match b {
                b'"' | b'\'' => quote = Some(b),
                b'<' => depth += 1,
                b'>' => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        Err(XmlError::at_line(start_line, "unterminated DOCTYPE"))
    }

    fn parse_name(&mut self) -> Result<String, XmlError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if is_name_char(b, self.pos == start) {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(XmlError::at_line(self.line, "expected XML identifier"));
        }
        Ok(self.src[start..self.pos].to_owned())
    }

    fn parse_closing_tag(&mut self) -> Result<String, XmlError> {
        let line = self.line;
        self.advance_bytes(2); // "</"
        self.skip_ws();
        let name = self.parse_name()?;
        self.skip_ws();
        if self.peek() != Some(b'>') {
            return Err(XmlError::at_line(
                line,
                format!("expected '>' to close '</{name}'"),
            ));
        }
        self.advance_bytes(1);
        Ok(name)
    }

    fn parse_opening_tag(&mut self) -> Result<(XmlElement, bool), XmlError> {
        let elem_line = self.line;
        self.advance_bytes(1); // '<'
        let tag = self.parse_name()?;
        let mut attrs: Vec<(String, String)> = Vec::new();

        loop {
            let had_ws = self
                .peek()
                .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
            self.skip_ws();
            match self.peek() {
                None => {
                    return Err(XmlError::at_line(
                        elem_line,
                        format!("unexpected end of input inside '<{tag}>'"),
                    ));
                }
                Some(b'>') => {
                    self.advance_bytes(1);
                    return Ok((
                        XmlElement {
                            tag,
                            attrs,
                            children: Vec::new(),
                            line: elem_line,
                            include_dir: None,
                        },
                        false,
                    ));
                }
                Some(b'/') => {
                    self.advance_bytes(1);
                    if self.peek() != Some(b'>') {
                        return Err(XmlError::at_line(
                            self.line,
                            format!("expected '>' after '/' in '<{tag}/>'"),
                        ));
                    }
                    self.advance_bytes(1);
                    return Ok((
                        XmlElement {
                            tag,
                            attrs,
                            children: Vec::new(),
                            line: elem_line,
                            include_dir: None,
                        },
                        true,
                    ));
                }
                Some(_) => {
                    if !had_ws && !attrs.is_empty() {
                        return Err(XmlError::at_line(
                            self.line,
                            format!("missing whitespace between attributes in '<{tag}>'"),
                        ));
                    }
                    let attr_line = self.line;
                    let key = self.parse_name()?;
                    self.skip_ws();
                    if self.peek() != Some(b'=') {
                        return Err(XmlError::at_line(
                            attr_line,
                            format!("expected '=' after attribute '{key}' in '<{tag}>'"),
                        ));
                    }
                    self.advance_bytes(1);
                    self.skip_ws();
                    let quote = match self.peek() {
                        Some(b'"') => b'"',
                        Some(b'\'') => b'\'',
                        _ => {
                            return Err(XmlError::at_line(
                                attr_line,
                                format!("expected quoted value for attribute '{key}' in '<{tag}>'"),
                            ));
                        }
                    };
                    self.advance_bytes(1);
                    let val_start = self.pos;
                    while let Some(b) = self.peek() {
                        if b == quote {
                            break;
                        }
                        if b == b'\n' {
                            self.line += 1;
                        }
                        self.pos += 1;
                    }
                    if self.peek() != Some(quote) {
                        return Err(XmlError::at_line(
                            attr_line,
                            format!("unterminated attribute value for '{key}' in '<{tag}>'"),
                        ));
                    }
                    let raw_val = &self.src[val_start..self.pos];
                    self.advance_bytes(1); // closing quote
                    let decoded = decode_entities(raw_val, attr_line)?;
                    if attrs.iter().any(|(k, _)| *k == key) {
                        return Err(XmlError::at_line(
                            attr_line,
                            format!("duplicate attribute '{key}' in '<{tag}>'"),
                        ));
                    }
                    attrs.push((key, decoded));
                }
            }
        }
    }
}

#[inline]
const fn is_name_char(b: u8, first: bool) -> bool {
    if b.is_ascii_alphabetic() || b == b'_' || b == b':' || b >= 0x80 {
        return true;
    }
    if !first && (b.is_ascii_digit() || b == b'-' || b == b'.') {
        return true;
    }
    false
}

/// Decode XML predefined and numeric character references (`&amp;`, `&#10;`, `&#x0A;`).
fn decode_entities(raw: &str, line: usize) -> Result<String, XmlError> {
    if !raw.contains('&') {
        return Ok(raw.to_owned());
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        let Some(semi) = rest.find(';') else {
            return Err(XmlError::at_line(line, "unterminated XML entity reference"));
        };
        let entity = &rest[..semi];
        rest = &rest[semi + 1..];
        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            s if s.starts_with("#x") || s.starts_with("#X") => {
                let code = u32::from_str_radix(&s[2..], 16).map_err(|_| {
                    XmlError::at_line(line, format!("invalid hex character reference '&{s};'"))
                })?;
                let ch = char::from_u32(code).ok_or_else(|| {
                    XmlError::at_line(line, format!("invalid Unicode scalar value '&{s};'"))
                })?;
                out.push(ch);
            }
            s if s.starts_with('#') => {
                let code = s[1..].parse::<u32>().map_err(|_| {
                    XmlError::at_line(line, format!("invalid numeric character reference '&{s};'"))
                })?;
                let ch = char::from_u32(code).ok_or_else(|| {
                    XmlError::at_line(line, format!("invalid Unicode scalar value '&{s};'"))
                })?;
                out.push(ch);
            }
            other => {
                return Err(XmlError::at_line(
                    line,
                    format!("unknown XML entity '&{other};'"),
                ));
            }
        }
    }
    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_xml_entities_cdata_and_comments() {
        let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<mujoco model="a &amp; b">
  <!-- top comment -->
  <custom>
    <text name="note"><![CDATA[raw <tag> & "quotes"]]></text>
  </custom>
  <worldbody>
    <geom name="g1" size='0.5'/>
  </worldbody>
</mujoco>"#;
        let doc = XmlDoc::parse(xml).expect("parse valid XML");
        assert_eq!(doc.root.tag, "mujoco");
        assert_eq!(doc.root.attr("model"), Some("a & b"));
        assert_eq!(doc.root.leading_comment(), Some(" top comment "));
        let custom = doc.root.first_child_named("custom").expect("custom");
        let text = custom.first_child_named("text").expect("text");
        assert_eq!(text.cdata_sections(), vec!["raw <tag> & \"quotes\""]);
    }

    #[test]
    fn rejects_mismatched_and_unclosed_tags() {
        assert!(XmlDoc::parse("<mujoco><worldbody></mujoco>").is_err());
        assert!(XmlDoc::parse("<mujoco><worldbody>").is_err());
        assert!(XmlDoc::parse("<mujoco a=\"1\" a=\"2\"/>").is_err());
    }
}
